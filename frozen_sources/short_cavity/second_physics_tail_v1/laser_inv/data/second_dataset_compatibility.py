"""Direct, train-only six-error compatibility for the frozen CNT dataset."""

import json
from pathlib import Path

import numpy as np
import torch

from laser_inv.data.dispersion_compatibility import (
    ERROR_NAMES, _fit, _relative_l2, _sorted_relative_neighbors,
)
from laser_inv.data.raw_store import _file_sha256
from laser_inv.data.second_dataset_inverse import SecondDatasetInverseDataset


PROTOCOL = "second-dataset-direct-compatible-v1"
ERROR_DEFINITION = {
    "autocorrelation": "weighted-relative-L2-normalized-ACF",
    "osa": "weighted-relative-L2-normalized-0.2nm-OSA",
    "i0_time": "relative-sech-I0-raw-time-power",
    "i0_spectrum": "relative-sech-I0-raw-spectrum",
    "width_time": "relative-sech-FWHM-normalized-ACF",
    "width_spectrum": "relative-sech-FWHM-normalized-OSA",
}


def _mode_ids(labels, records, separation=.025):
    """First-dataset parameter components, scaled by frozen CNT range widths."""
    adjacency = {case_id: set() for case_id in labels}
    scales = np.asarray([.05, .2, 20.])
    for index, left_id in enumerate(labels):
        left = records[left_id]
        for right_id in labels[index + 1:]:
            right = records[right_id]
            if left["oc_class"] != right["oc_class"]:
                continue
            distance = np.linalg.norm((np.asarray(left["parameters"], dtype=float)
                                       - np.asarray(right["parameters"], dtype=float)) / scales)
            if distance < separation:
                adjacency[left_id].add(right_id)
                adjacency[right_id].add(left_id)
    modes, remaining = {}, set(labels)
    while remaining:
        mode = f"mode-{len(set(modes.values())):03d}"
        component, pending = set(), [min(remaining)]
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            pending.extend(sorted(adjacency[current] - component, reverse=True))
        remaining -= component
        modes.update({case_id: mode for case_id in component})
    return modes


def _dataset(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    cases, splits = set(), {}
    for row in manifest["cases"]:
        case_id = row["case_id"]
        if (not isinstance(case_id, str) or not case_id
                or Path(case_id).name != case_id or case_id in {".", ".."}):
            raise ValueError("invalid manifest case_id")
        if case_id in cases:
            raise ValueError("duplicate manifest case_id")
        cases.add(case_id)
        configuration = row["configuration_id"]
        if splits.setdefault(configuration, row["split"]) != row["split"]:
            raise ValueError("configuration split crossing")
    dataset = SecondDatasetInverseDataset(root, "train")
    if not len(dataset):
        raise ValueError("no completed positive train records")
    expected = {row["case_id"]: row for row in manifest["cases"]}
    records = {}
    for record, payload in dataset.rows:
        case_id = record["case_id"]
        if any(record.get(key) != value for key, value in expected[case_id].items()):
            raise ValueError("record/manifest source identity mismatch")
        reference = record.get("physics", {}).get("reference_wavelength_nm")
        if (isinstance(reference, bool) or not isinstance(reference, (int, float))
                or not np.isfinite(reference) or reference <= 0):
            raise ValueError("missing or invalid reference wavelength")
        records[case_id] = {
            "configuration_id": record["configuration_id"], "split": "train",
            "parameters": [record[key] for key in ("edf_m", "smf_m", "pump_mW")],
            "output_fraction": record["output_fraction"], "seed": record["seed"],
            "reference_wavelength_nm": reference,
            "record_sha256": _file_sha256(payload.parent / "record.json"),
            "payload_sha256": record["curves_sha256"],
        }
        if not np.isfinite(records[case_id]["parameters"]).all():
            raise ValueError("nonfinite source parameters")
    if len({record["reference_wavelength_nm"] for record in records.values()}) != 1:
        raise ValueError("inconsistent reference wavelength in frozen train records")
    return dataset, records


def _scalar_labels(item):
    reference = item["reference_wavelength_nm"] * 1e-9
    physics = item["physics"]
    ac_axis, ac, _ = item["time"]
    osa_axis, osa, _ = item["spectrum"]
    return np.asarray([
        float(_fit(physics["time_ps"] * 1e-12, physics["time_power_W"])["i0"]),
        float(_fit(physics["wavelength_nm"] * 1e-9,
                   physics["spectrum_W_per_nm"], center=reference)["i0"]),
        float(_fit(ac_axis, ac)["fwhm"]),
        float(_fit(osa_axis, osa, center=reference)["fwhm"]),
    ])


def direct_errors(observation, candidate):
    """Use first-dataset six-error semantics with the stored CNT reference."""
    if observation["reference_wavelength_nm"] != candidate["reference_wavelength_nm"]:
        raise ValueError("candidate and observation reference wavelength differ")
    curve_errors = []
    for key in ("time", "spectrum"):
        axis, target, _ = observation[key]
        candidate_axis, curve, _ = candidate[key]
        if axis.shape != candidate_axis.shape or not torch.allclose(
                axis.to(candidate_axis), candidate_axis, rtol=1e-5, atol=1e-12):
            raise ValueError("candidate and observation measurement axes differ")
        curve_errors.append(float(_relative_l2(candidate_axis, curve, target.to(curve))))
    observed = observation.get("scalar_labels")
    predicted = candidate.get("scalar_labels")
    observed = _scalar_labels(observation) if observed is None else observed
    predicted = _scalar_labels(candidate) if predicted is None else predicted
    scalar_errors = np.abs(predicted - observed) / np.maximum(np.abs(observed), 1e-30)
    return dict(zip(ERROR_NAMES, [*curve_errors, *map(float, scalar_errors)]))


def build_direct_compatible_labels(dataset_dir, *, threshold=.05):
    if isinstance(threshold, bool) or threshold != .05:
        raise ValueError("threshold must equal the frozen protocol value 0.05")
    root = Path(dataset_dir)
    dataset, records = _dataset(root)
    items = []
    for index, (record, payload) in enumerate(dataset.rows):
        item = dict(dataset[index])
        with np.load(payload, allow_pickle=False) as arrays:
            names = ("time_ps", "time_power_W", "wavelength_nm", "spectrum_W_per_nm")
            if not set(names).issubset(arrays.files):
                raise ValueError("missing raw physical curves for six-error labels")
            item["physics"] = {name: torch.as_tensor(np.array(arrays[name]), dtype=torch.float64)
                               for name in names}
        for axis_key, curve_key in (("time_ps", "time_power_W"),
                                    ("wavelength_nm", "spectrum_W_per_nm")):
            axis, curve = item["physics"][axis_key], item["physics"][curve_key]
            if (axis.ndim != 1 or axis.numel() < 2 or curve.shape != axis.shape
                    or not torch.isfinite(axis).all() or not torch.isfinite(curve).all()
                    or (torch.diff(axis) <= 0).any() or (curve < 0).any() or curve.max() <= 0):
                raise ValueError("invalid raw physical curves")
        item["reference_wavelength_nm"] = records[record["case_id"]]["reference_wavelength_nm"]
        item["scalar_labels"] = _scalar_labels(item)
        if not np.isfinite(item["scalar_labels"]).all() or (item["scalar_labels"] <= 0).any():
            raise ValueError("invalid scalar width or peak labels")
        records[item["case_id"]]["oc_class"] = item["oc_class"]
        items.append(item)

    labels = {case_id: [case_id] for case_id in records}
    edges, comparisons = [], 0
    for oc in sorted({item["oc_class"] for item in items}):
        group = [item for item in items if item["oc_class"] == oc]
        scalars = np.stack([item["scalar_labels"] for item in group])
        neighbors = [_sorted_relative_neighbors(scalars[:, column], threshold)
                     for column in range(4)]
        for index, observation in enumerate(group):
            candidates = neighbors[0][index]
            for column in range(1, 4):
                candidates = np.intersect1d(candidates, neighbors[column][index], assume_unique=True)
            for candidate_index in candidates:
                if candidate_index == index:
                    continue
                candidate = group[int(candidate_index)]
                comparisons += 1
                errors = direct_errors(observation, candidate)
                if all(np.isfinite(value) and 0 <= value <= threshold for value in errors.values()):
                    labels[observation["case_id"]].append(candidate["case_id"])
                    edges.append({"observation_case_id": observation["case_id"],
                                  "label_case_id": candidate["case_id"], "errors": errors})
    return {
        "protocol": PROTOCOL, "threshold": threshold, "separation": .025,
        "error_definition": ERROR_DEFINITION,
        "dataset": {"manifest_sha256": _file_sha256(root / "manifest.json")},
        "records": records,
        "labels_by_observation": {key: sorted(value) for key, value in labels.items()},
        "mode_ids": {key: _mode_ids(sorted(value), records) for key, value in labels.items()},
        "edges": sorted(edges, key=lambda edge: (edge["observation_case_id"], edge["label_case_id"])),
        "audit": {"train_records": len(records), "direct_edges": len(edges),
                  "split_crossings": 0, "curve_comparisons": comparisons},
    }


def cap_direct_compatible_labels(artifact, *, max_labels=50):
    """Keep self and physically closest representatives of distinct modes."""
    if max_labels != 50:
        raise ValueError("frozen compatible-label cap must equal 50")
    evidence = {(edge["observation_case_id"], edge["label_case_id"]): edge
                for edge in artifact["edges"]}
    labels = {}
    for observation, targets in artifact["labels_by_observation"].items():
        def rank(target):
            errors = evidence[(observation, target)]["errors"]
            return max(errors.values()), sum(errors.values()), target

        modes = artifact["mode_ids"][observation]
        champions = {}
        for target in targets:
            if target == observation or modes[target] == modes[observation]:
                continue
            mode = modes[target]
            if mode not in champions or rank(target) < rank(champions[mode]):
                champions[mode] = target
        selected = [observation]
        selected.extend(sorted(champions.values(), key=rank)[:max_labels - 1])
        selected_set = set(selected)
        selected.extend(target for target in sorted(
            (target for target in targets if target not in selected_set), key=rank)
            [:max_labels - len(selected)])
        labels[observation] = sorted(selected)

    kept = {(observation, target) for observation, targets in labels.items()
            for target in targets if target != observation}
    result = dict(artifact)
    result["labels_by_observation"] = labels
    result["edges"] = [edge for edge in artifact["edges"]
                       if (edge["observation_case_id"], edge["label_case_id"]) in kept]
    result["mode_ids"] = {observation: _mode_ids(targets, artifact["records"])
                          for observation, targets in labels.items()}
    result["audit"] = {**artifact["audit"], "direct_edges": len(result["edges"])}
    result["selection"] = {
        "max_labels_per_observation": max_labels,
        "policy": "self_then_lowest_max_six_error_per_mode_then_lowest_error",
    }
    return result


def validate_direct_compatible_labels(artifact, dataset_dir):
    if artifact.get("separation") != .025:
        raise ValueError("separation must equal the frozen finite scalar 0.025")
    if (artifact.get("protocol") != PROTOCOL or artifact.get("threshold") != .05
            or artifact.get("error_definition") != ERROR_DEFINITION):
        raise ValueError("invalid frozen compatible-label protocol")
    root = Path(dataset_dir)
    if artifact.get("dataset") != {"manifest_sha256": _file_sha256(root / "manifest.json")}:
        raise ValueError("compatible-label manifest identity mismatch")
    dataset, expected = _dataset(root)
    for record in expected.values():
        record["oc_class"] = dataset.manifest["oc_categories"].index(record["output_fraction"])
    records, labels = artifact.get("records", {}), artifact.get("labels_by_observation", {})
    selection = artifact.get("selection")
    if selection is not None and (selection.get("max_labels_per_observation") != 50
            or selection.get("policy") !=
            "self_then_lowest_max_six_error_per_mode_then_lowest_error"
            or any(len(targets) > 50 for targets in labels.values())):
        raise ValueError("invalid capped compatible-label selection")
    if records != expected or set(labels) != set(records):
        raise ValueError("compatible-label source identity mismatch")
    expected_pairs = set()
    for case_id, targets in labels.items():
        if case_id not in targets or len(targets) != len(set(targets)) or not set(targets) <= set(records):
            raise ValueError("invalid train label set or missing self-label")
        expected_pairs.update((case_id, target) for target in targets if target != case_id)
    pairs = set()
    for edge in artifact.get("edges", []):
        pair = edge.get("observation_case_id"), edge.get("label_case_id")
        errors = edge.get("errors", {})
        if (pair not in expected_pairs or pair in pairs or set(errors) != set(ERROR_NAMES)
                or records[pair[0]]["oc_class"] != records[pair[1]]["oc_class"]
                or not all(isinstance(value, (int, float)) and np.isfinite(value)
                           and 0 <= value <= .05 for value in errors.values())):
            raise ValueError("invalid direct-edge evidence")
        pairs.add(pair)
    if pairs != expected_pairs:
        raise ValueError("direct labels lack exact edge evidence")
    if artifact.get("mode_ids") != {
            case_id: _mode_ids(targets, records) for case_id, targets in labels.items()}:
        raise ValueError("mode IDs do not match direct label sets")
    audit = artifact.get("audit", {})
    if (audit.get("train_records") != len(records) or audit.get("direct_edges") != len(pairs)
            or audit.get("split_crossings") != 0
            or not isinstance(audit.get("curve_comparisons"), int)
            or audit["curve_comparisons"] < len(pairs)):
        raise ValueError("invalid compatible-label audit")
    return artifact
