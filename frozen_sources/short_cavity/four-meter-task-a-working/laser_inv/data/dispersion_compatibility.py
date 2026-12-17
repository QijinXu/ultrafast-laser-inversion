"""Direct six-error compatibility for stable dispersion training records."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from laser_inv.physics.observables import sech_observables

from .dispersion_inverse import DispersionInverseDataset


ERROR_NAMES = ("autocorrelation", "osa", "i0_time", "i0_spectrum",
               "width_time", "width_spectrum")


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _weights(axis):
    spacing = torch.diff(axis).abs()
    return torch.cat((spacing[:1] / 2,
                      (spacing[:-1] + spacing[1:]) / 2,
                      spacing[-1:] / 2))


def _relative_l2(axis, predicted, target):
    weights = _weights(axis)
    return torch.sqrt((weights * (predicted - target).square()).sum()
                      / (weights * target.square()).sum().clamp_min(1e-30))


def _relative(predicted, target):
    return (predicted - target).abs() / target.abs().clamp_min(1e-30)


def _fit(axis, curve, *, center=None):
    return sech_observables(axis, curve, torch.ones_like(axis, dtype=torch.bool),
                            center=center)


def direct_errors(observation, candidate):
    """Return the evaluator's six directed errors for two stored records."""
    observation_ac_axis, observation_ac, _ = observation["time"]
    candidate_ac_axis, candidate_ac, _ = candidate["time"]
    observation_osa_axis, observation_osa, _ = observation["spectrum"]
    candidate_osa_axis, candidate_osa, _ = candidate["spectrum"]
    if not (torch.allclose(candidate_ac_axis, observation_ac_axis.to(candidate_ac_axis),
                           rtol=1e-5, atol=1e-12)
            and torch.allclose(candidate_osa_axis,
                               observation_osa_axis.to(candidate_osa_axis),
                               rtol=1e-5, atol=1e-12)):
        raise ValueError("candidate and observation measurement axes differ")

    reference_nm = 1565.4
    observation_physics = observation["physics"]
    candidate_physics = candidate["physics"]
    candidate_time = _fit(candidate_physics["time_ps"] * 1e-12,
                          candidate_physics["time_power_W"])
    observation_time = _fit(observation_physics["time_ps"] * 1e-12,
                            observation_physics["time_power_W"])
    candidate_spectrum = _fit(candidate_physics["wavelength_nm"] * 1e-9,
                              candidate_physics["spectrum_W_per_nm"],
                              center=reference_nm * 1e-9)
    observation_spectrum = _fit(observation_physics["wavelength_nm"] * 1e-9,
                                observation_physics["spectrum_W_per_nm"],
                                center=reference_nm * 1e-9)
    candidate_ac_fit = _fit(candidate_ac_axis, candidate_ac)
    observation_ac_fit = _fit(observation_ac_axis.to(candidate_ac_axis),
                              observation_ac.to(candidate_ac))
    candidate_osa_fit = _fit(candidate_osa_axis, candidate_osa,
                             center=reference_nm * 1e-9)
    observation_osa_fit = _fit(observation_osa_axis.to(candidate_osa_axis),
                               observation_osa.to(candidate_osa),
                               center=reference_nm * 1e-9)
    return {
        "autocorrelation": float(_relative_l2(
            candidate_ac_axis, candidate_ac, observation_ac.to(candidate_ac))),
        "osa": float(_relative_l2(
            candidate_osa_axis, candidate_osa, observation_osa.to(candidate_osa))),
        "i0_time": float(_relative(candidate_time["i0"], observation_time["i0"])),
        "i0_spectrum": float(_relative(candidate_spectrum["i0"],
                                       observation_spectrum["i0"])),
        "width_time": float(_relative(candidate_ac_fit["fwhm"],
                                       observation_ac_fit["fwhm"])),
        "width_spectrum": float(_relative(candidate_osa_fit["fwhm"],
                                           observation_osa_fit["fwhm"])),
    }


def _mode_ids(labels, records, separation=.025):
    adjacency = {run_id: set() for run_id in labels}
    for left_index, left_id in enumerate(labels):
        left = records[left_id]
        for right_id in labels[left_index + 1:]:
            right = records[right_id]
            if left["oc_class"] != right["oc_class"]:
                continue
            distance = np.linalg.norm((np.asarray(left["parameters"], dtype=float)
                                       - np.asarray(right["parameters"], dtype=float))
                                      / np.asarray([2., 2., 70.]))
            if distance < separation:
                adjacency[left_id].add(right_id)
                adjacency[right_id].add(left_id)
    result, remaining = {}, set(labels)
    for mode_index in range(len(labels)):
        if not remaining:
            break
        start = min(remaining)
        component, pending = set(), [start]
        while pending:
            current = pending.pop()
            if current in component:
                continue
            component.add(current)
            pending.extend(sorted(adjacency[current] - component, reverse=True))
        remaining -= component
        for run_id in component:
            result[run_id] = f"mode-{mode_index:03d}"
    return result


def _target_tuple(record):
    edf, smf, pump = record["parameters"]
    return edf, smf, record["oc_class"], pump


def _sorted_relative_neighbors(values, threshold):
    """Return directed relative-error neighbours via a descending index."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("relative-neighbour labels must be a finite vector")
    order = np.argsort(-values, kind="stable")
    descending = values[order]
    result = []
    for value in values:
        radius = threshold * max(abs(value), 1e-30)
        lower = np.nextafter(value - radius, -np.inf)
        upper = np.nextafter(value + radius, np.inf)
        start = np.searchsorted(-descending, -upper, side="left")
        stop = np.searchsorted(-descending, -lower, side="right")
        result.append(order[start:stop])
    return result


def _scalar_labels(item):
    reference_nm = 1565.4
    ac_axis, ac, _ = item["time"]
    osa_axis, osa, _ = item["spectrum"]
    physics = item["physics"]
    time = _fit(physics["time_ps"] * 1e-12, physics["time_power_W"])
    spectrum = _fit(physics["wavelength_nm"] * 1e-9,
                    physics["spectrum_W_per_nm"], center=reference_nm * 1e-9)
    ac_fit = _fit(ac_axis, ac)
    osa_fit = _fit(osa_axis, osa, center=reference_nm * 1e-9)
    return np.asarray([float(time["i0"]), float(spectrum["i0"]),
                       float(ac_fit["fwhm"]), float(osa_fit["fwhm"])])


def _reject_duplicate_target_tuples(labels_by_observation, records):
    for observation, labels in labels_by_observation.items():
        seen = {}
        for label in labels:
            target = _target_tuple(records[label])
            previous = seen.get(target)
            if (previous is not None
                    and records[previous]["configuration_id"]
                    != records[label]["configuration_id"]):
                raise ValueError(
                    f"duplicate complete parameter tuple for {observation}")
            seen[target] = label


def _audit(records, labels_by_observation, direct_edges):
    sizes = [len(labels) for labels in labels_by_observation.values()]
    oc_counts = {str(oc): sum(record["oc_class"] == oc for record in records.values())
                 for oc in sorted({record["oc_class"] for record in records.values()})}
    parameters = np.asarray([record["parameters"] for record in records.values()])
    return {
        "train_records": len(records),
        "direct_edges": direct_edges,
        "singleton_rate": sum(size == 1 for size in sizes) / len(sizes),
        "split_crossings": 0,
        "oc_counts": oc_counts,
        "label_set_size": {"min": min(sizes), "max": max(sizes),
                           "mean": float(np.mean(sizes))},
        "parameter_ranges": {
            name: [float(parameters[:, index].min()),
                   float(parameters[:, index].max())]
            for index, name in enumerate(("edf_length_m", "smf_length_m", "pump_mW"))
        },
    }


def _design_train_ids(dataset_dir):
    design = json.loads((Path(dataset_dir) / "design.json").read_text(encoding="utf-8"))
    configurations = {row["configuration_id"]: row for row in design["configurations"]}
    run_ids = [run["run_id"] for run in design["runs"]]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("duplicate run_id in dataset design")
    return design, {run["run_id"] for run in design["runs"]
                    if configurations[run["configuration_id"]]["split"] == "train"}


def build_direct_compatible_labels(dataset_dir, *, threshold=.05, chunk_size=64):
    dataset_dir = Path(dataset_dir)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if threshold != .05:
        raise ValueError("threshold must equal the frozen protocol value 0.05")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    design, train_ids = _design_train_ids(dataset_dir)
    dataset = DispersionInverseDataset(dataset_dir, "train", include_physics=True)
    if not len(dataset):
        raise ValueError("no stable-positive train records")
    items = [dataset[index] for index in range(len(dataset))]
    records = {}
    for item in items:
        if item["run_id"] in records:
            raise ValueError("duplicate run_id in stable train records")
        if item["run_id"] not in train_ids:
            raise ValueError("compatible label has non-train endpoint")
        parameters = [float(value) for value in item["parameters"].tolist()]
        if len(parameters) != 3 or not all(np.isfinite(parameters)):
            raise ValueError("incomplete four-parameter train record")
        records[item["run_id"]] = {
            "configuration_id": item["configuration_id"],
            "payload_sha256": item["payload_sha256"],
            "parameters": parameters,
            "oc_class": int(item["oc_class"]),
        }

    scalar_labels = np.stack([_scalar_labels(item) for item in items])
    neighbours = [_sorted_relative_neighbors(scalar_labels[:, column], threshold)
                  for column in range(scalar_labels.shape[1])]
    labels_by_observation = {run_id: [run_id] for run_id in records}
    edges = []
    for observation_start in range(0, len(items), chunk_size):
        for observation_index in range(
                observation_start, min(observation_start + chunk_size, len(items))):
            candidate_indices = neighbours[0][observation_index]
            for column in range(1, scalar_labels.shape[1]):
                candidate_indices = np.intersect1d(
                    candidate_indices, neighbours[column][observation_index],
                    assume_unique=True)
            observation = items[observation_index]
            for candidate_index in candidate_indices:
                candidate = items[int(candidate_index)]
                if (candidate["run_id"] == observation["run_id"]
                        or candidate["configuration_id"]
                        == observation["configuration_id"]):
                    continue
                errors = direct_errors(observation, candidate)
                if all(np.isfinite(value) and value <= threshold
                       for value in errors.values()):
                    label_id = candidate["run_id"]
                    if label_id not in labels_by_observation[observation["run_id"]]:
                        labels_by_observation[observation["run_id"]].append(label_id)
                    edges.append({
                        "observation_run_id": observation["run_id"],
                        "label_run_id": label_id,
                        "errors": errors,
                    })
    for labels in labels_by_observation.values():
        labels.sort()
    _reject_duplicate_target_tuples(labels_by_observation, records)
    edges.sort(key=lambda edge: (edge["observation_run_id"], edge["label_run_id"]))
    modes = {run_id: _mode_ids(labels, records)
             for run_id, labels in labels_by_observation.items()}
    artifact = {
        "protocol": "dispersion-direct-compatible-v1",
        "threshold": float(threshold),
        "separation": .025,
        "dataset": {
            "design_sha256": _file_sha256(dataset_dir / "design.json"),
            "metadata": design["metadata"],
        },
        "records": records,
        "labels_by_observation": labels_by_observation,
        "edges": edges,
        "mode_ids": modes,
        "audit": _audit(records, labels_by_observation, len(edges)),
    }
    validate_direct_compatible_labels(artifact, dataset_dir)
    return artifact


def validate_direct_compatible_labels(artifact, dataset_dir):
    dataset_dir = Path(dataset_dir)
    design, train_ids = _design_train_ids(dataset_dir)
    if artifact.get("protocol") != "dispersion-direct-compatible-v1":
        raise ValueError("invalid compatible-label protocol")
    threshold = artifact.get("threshold")
    separation = artifact.get("separation")
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not np.isfinite(threshold) or threshold != .05):
        raise ValueError("threshold must equal the frozen finite scalar 0.05")
    if (isinstance(separation, bool) or not isinstance(separation, (int, float))
            or not np.isfinite(separation) or separation != .025):
        raise ValueError("separation must equal the frozen finite scalar 0.025")
    if artifact.get("dataset", {}).get("design_sha256") != _file_sha256(dataset_dir / "design.json"):
        raise ValueError("compatible-label design hash mismatch")
    if artifact["dataset"].get("metadata") != design["metadata"]:
        raise ValueError("compatible-label dataset metadata mismatch")
    records = artifact.get("records", {})
    labels_by_observation = artifact.get("labels_by_observation", {})
    if not records or set(records) != set(labels_by_observation):
        raise ValueError("compatible-label record set mismatch")
    if not set(records).issubset(train_ids):
        raise ValueError("compatible label has non-train endpoint")
    dataset = DispersionInverseDataset(dataset_dir, "train", include_physics=True)
    expected_records = {}
    for index in range(len(dataset)):
        item = dataset[index]
        expected_records[item["run_id"]] = {
            "configuration_id": item["configuration_id"],
            "payload_sha256": item["payload_sha256"],
            "parameters": [float(value) for value in item["parameters"].tolist()],
            "oc_class": int(item["oc_class"]),
        }
    if records != expected_records:
        raise ValueError("compatible-label stable identity or hash mismatch")
    for run_id, labels in labels_by_observation.items():
        if run_id not in labels:
            raise ValueError(f"missing original label for {run_id}")
        if len(labels) != len(set(labels)):
            raise ValueError(f"duplicate label ID for {run_id}")
        if not set(labels).issubset(records):
            raise ValueError("compatible label has non-train endpoint")
    _reject_duplicate_target_tuples(labels_by_observation, records)
    edge_pairs = set()
    for edge in artifact.get("edges", []):
        pair = (edge.get("observation_run_id"), edge.get("label_run_id"))
        if not set(pair).issubset(records):
            raise ValueError("compatible edge has non-train endpoint")
        if pair[0] == pair[1]:
            raise ValueError("direct edge cannot be an original self-label")
        if pair in edge_pairs:
            raise ValueError("duplicate direct edge")
        edge_pairs.add(pair)
        errors = edge.get("errors", {})
        if (set(errors) != set(ERROR_NAMES)
                or not all(np.isfinite(value) and value <= threshold
                           for value in errors.values())):
            raise ValueError("invalid direct-edge evidence")
        if pair[1] not in labels_by_observation[pair[0]]:
            raise ValueError("edge label missing from direct label set")
    expected_pairs = {(observation, label)
                      for observation, labels in labels_by_observation.items()
                      for label in labels if label != observation}
    if edge_pairs != expected_pairs:
        raise ValueError("direct label set lacks exact edge evidence")
    expected_modes = {run_id: _mode_ids(labels, records)
                      for run_id, labels in labels_by_observation.items()}
    if artifact.get("mode_ids") != expected_modes:
        raise ValueError("mode IDs do not match direct label sets")
    if artifact.get("audit") != _audit(records, labels_by_observation, len(edge_pairs)):
        raise ValueError("compatible-label audit fields mismatch")
    return artifact
