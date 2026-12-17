"""Deterministic, design-only single-pulse sampling and leakage-safe splits."""

from collections import defaultdict

from laser_inv.data.adjustable import (
    LENGTH_BOUNDS_M, OC_FRACTIONS, TASK_VERSION, configuration_id,
    in_holdout, valid_lengths,
)


PILOT_SAMPLING_SEED = 20260917
FORMAL_SAMPLING_SEED = 20260918
PILOT_NOISE_SEEDS = (1701, 1702)
FORMAL_NOISE_SEEDS = (1801, 1802, 1803)


def _point_key(lengths, oc_class):
    return configuration_id(lengths, oc_class)


def _fixed_points():
    (e0, e1), (s0, s1) = LENGTH_BOUNDS_M
    low_total, high_total = e1 + s0, e0 + s1
    vertices = ((e0, low_total - e0), (e1, low_total - e1),
                (e1, high_total - e1), (e0, high_total - e0))
    middles = tuple(tuple((a + b) / 2 for a, b in zip(vertices[i], vertices[(i + 1) % 4])) for i in range(4))
    return (*vertices, *middles, (.475, 5.690548592369413))


def _sobol_points(count, seed, *, holdout, excluded):
    from torch.quasirandom import SobolEngine

    engine = SobolEngine(2, scramble=True, seed=seed)
    (e0, e1), (s0, s1) = LENGTH_BOUNDS_M
    points = []
    while len(points) < count:
        for u, v in engine.draw(256).tolist():
            lengths = (e0 + (e1 - e0) * u, s0 + (s1 - s0) * v)
            if not valid_lengths(lengths) or in_holdout(lengths) != holdout or lengths in excluded:
                continue
            points.append(lengths)
            excluded.add(lengths)
            if len(points) == count:
                break
    return points


def _assemble(stage, points_by_class, sampling_seed, noise_seeds):
    configurations, runs = [], []
    for oc_class, points in enumerate(points_by_class):
        for lengths in points:
            config_id = configuration_id(lengths, oc_class)
            configurations.append({"stage_id": stage, "configuration_id": config_id,
                                   "oc_class": oc_class, "oc_fraction": OC_FRACTIONS[oc_class],
                                   "lengths_m": lengths, "in_holdout": in_holdout(lengths)})
            for seed in noise_seeds:
                runs.append({"stage_id": stage, "configuration_id": config_id,
                             "group_id": config_id, "seed": seed,
                             "run_id": f"{stage}:{config_id}:{seed}"})
    return {"stage_id": stage, "metadata": {"task_version": TASK_VERSION,
            "sampling_seed": sampling_seed, "noise_seeds": noise_seeds},
            "configurations": configurations, "runs": runs}


def pilot_design():
    fixed = _fixed_points()
    if len(fixed) != 9 or any(not valid_lengths(p) or in_holdout(p) for p in fixed):
        raise ValueError("pilot fixed points are infeasible or in holdout")
    inner = _sobol_points(23, PILOT_SAMPLING_SEED, holdout=False, excluded=set(fixed))
    return _assemble("single_pulse_pilot", [(*inner, *fixed) for _ in OC_FRACTIONS],
                     PILOT_SAMPLING_SEED, PILOT_NOISE_SEEDS)


def formal_design(pilot):
    if pilot["stage_id"] != "single_pulse_pilot":
        raise ValueError("formal design requires the independent pilot design")
    pilot_points = {tuple(row["lengths_m"]) for row in pilot["configurations"]}
    block = _sobol_points(16, FORMAL_SAMPLING_SEED, holdout=True, excluded=set(pilot_points))
    outside = _sobol_points(112, FORMAL_SAMPLING_SEED + 1,
                            holdout=False, excluded=set(pilot_points) | set(block))
    return _assemble("single_pulse_formal", [(*block, *outside) for _ in OC_FRACTIONS],
                     FORMAL_SAMPLING_SEED, FORMAL_NOISE_SEEDS)


def grouped_split(records, direct_edges, num_classes=len(OC_FRACTIONS)):
    """Split configuration IDs; edges are direct compatibility, never inferred labels."""
    by_id = {r["configuration_id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate configuration ID")
    if any(r["label"] not in (0, 1) or type(r["label"]) is not int or
           type(r["oc_class"]) is not int or not 0 <= r["oc_class"] < num_classes
           for r in records):
        raise ValueError("binary labels and valid OC classes required")
    if {r["label"] for r in records} != {0, 1}:
        raise ValueError("infeasible class balance: both binary labels required")
    parent = {key: key for key in by_id}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for left, right in direct_edges:
        if left not in by_id or right not in by_id:
            raise ValueError("compatibility edge references unknown configuration")
        parent[find(left)] = find(right)
    components = defaultdict(list)
    for key in by_id:
        components[find(key)].append(key)
    result = {name: [] for name in ("train", "validation", "test", "block_test", "buffer")}
    available = []
    for members in components.values():
        held = [key for key in members if by_id[key]["in_holdout"]]
        if held:
            result["block_test"].extend(held)
            result["buffer"].extend(key for key in members if key not in held)
        else:
            available.append(members)
    declared_strata = {(r["oc_class"], r["label"]) for r in records}
    strata = sorted({(r["oc_class"], r["label"]) for r in records
                     if not r["in_holdout"] and r["configuration_id"] not in result["buffer"]})
    if declared_strata != set(strata):
        raise ValueError("infeasible class balance after holdout isolation")
    totals = {stratum: sum((r["oc_class"], r["label"]) == stratum for r in records
                           if not r["in_holdout"] and r["configuration_id"] not in result["buffer"])
              for stratum in strata}
    # Scarce strata first; assign whole components to the largest fractional deficit.
    available.sort(key=lambda members: (min(totals[(by_id[k]["oc_class"], by_id[k]["label"])] for k in members), -len(members), members[0]))
    counts = {name: defaultdict(int) for name in ("train", "validation", "test")}
    shares = {"train": .70, "validation": .15, "test": .15}
    for members in available:
        composition = defaultdict(int)
        for key in members:
            row = by_id[key]
            composition[(row["oc_class"], row["label"])] += 1
        destination = max(shares, key=lambda name: (
            sum((totals[s] * shares[name] - counts[name][s]) * amount / max(totals[s], 1)
                for s, amount in composition.items()),
            -sum(counts[name].values()), name))
        result[destination].extend(members)
        for stratum, amount in composition.items():
            counts[destination][stratum] += amount
    for stratum, total in totals.items():
        if any(counts[name][stratum] == 0 for name in shares):
            raise ValueError(f"infeasible class balance for OC/label {stratum}")
    return result


def adaptive_extension(pool, existing, train_positive_rates, max_per_oc=64, direct_edges=()):
    """Select at most 32 high-score and 32 boundary points per OC from a supplied pool."""
    if not 0 <= max_per_oc <= 64:
        raise ValueError("max_per_oc must be between 0 and 64")
    blocked = {r["configuration_id"] for r in existing if
               in_holdout(r["lengths_m"]) or r.get("split") in
               ("validation", "test", "block_test", "buffer")}
    edges = tuple(direct_edges)
    while True:
        expanded = blocked | {other for left, right in edges for member, other in ((left, right), (right, left)) if member in blocked}
        if expanded == blocked:
            break
        blocked = expanded
    seen = {_point_key(row["lengths_m"], row["oc_class"]) for row in existing}
    if any(not isinstance(row.get("probability"), (int, float)) or
           not 0 <= row["probability"] <= 1 for row in pool):
        raise ValueError("finite candidate probabilities in [0, 1] required")
    selected = []
    for oc_class in range(len(OC_FRACTIONS)):
        rate = train_positive_rates.get(oc_class)
        if rate is None or not 0 <= rate <= 1:
            raise ValueError("training positive rate required for every OC class")
        if rate >= .10 or max_per_oc == 0:
            continue
        candidates = [r for r in pool if r["oc_class"] == oc_class and
                      valid_lengths(r["lengths_m"]) and not in_holdout(r["lengths_m"]) and
                      _point_key(r["lengths_m"], oc_class) not in seen]
        high = sorted(candidates, key=lambda r: (-r["probability"], tuple(r["lengths_m"])))
        boundary = sorted(candidates, key=lambda r: (abs(r["probability"] - .5), tuple(r["lengths_m"])))
        quotas = (min(32, (max_per_oc + 1) // 2), min(32, max_per_oc // 2))
        for stream, quota in zip((high, boundary), quotas):
            if quota == 0:
                continue
            added = 0
            for row in stream:
                key = _point_key(row["lengths_m"], oc_class)
                if key in seen:
                    continue
                seen.add(key)
                added += 1
                if row["configuration_id"] in blocked:
                    if added == quota:
                        break
                    continue
                selected.append({"configuration_id": configuration_id(row["lengths_m"], oc_class),
                                 "oc_class": oc_class, "oc_fraction": OC_FRACTIONS[oc_class],
                                 "lengths_m": tuple(row["lengths_m"]), "split": "train"})
                if added == quota:
                    break
    return selected
