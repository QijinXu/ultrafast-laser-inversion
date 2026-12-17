"""Frozen stable-positive validation record selection."""

import hashlib
import json
from pathlib import Path

from laser_inv.data.dispersion_inverse import DispersionInverseDataset


def _order_key(run_id, seed):
    return hashlib.sha256(f"{seed}:{run_id}".encode()).hexdigest()


def build_validation_manifest(dataset_dir: Path, *, per_class: int = 4,
                              seed: int = 20260927) -> dict:
    rows = DispersionInverseDataset(dataset_dir, "validation", include_physics=True)
    metadata = json.loads((Path(dataset_dir) / "design.json").read_text(
        encoding="utf-8"))["metadata"]
    grouped = {index: [] for index in range(8)}
    for index in range(len(rows)):
        item = rows[index]
        grouped[int(item["oc_class"])].append(item)
    if per_class < 1 or any(len(grouped[index]) < per_class for index in grouped):
        raise ValueError("insufficient stable-positive validation records per OC class")
    selected = [item for oc in range(8) for item in sorted(
        grouped[oc], key=lambda row: _order_key(row["run_id"], seed))[:per_class]]
    return {
        "protocol": "dispersion-freeze-v1", "selection_seed": seed,
        "source_commit": metadata["source_commit"],
        "data_protocol_version": metadata["data_protocol_version"],
        "measurement_version": metadata["measurement_version"],
        "run_ids": [row["run_id"] for row in selected],
        "payload_sha256": [row["payload_sha256"] for row in selected],
        "oc_counts": {str(i): per_class for i in range(8)},
        "num_samples": 50, "seeds": [20261001, 20261002, 20261003],
        "error_threshold": 0.05, "separation": 0.025,
    }


def build_test_manifest(dataset_dir: Path, *, total: int = 50,
                        seed: int = 20260929) -> dict:
    rows = DispersionInverseDataset(dataset_dir, "test", include_physics=True)
    metadata = json.loads((Path(dataset_dir) / "design.json").read_text(
        encoding="utf-8"))["metadata"]
    grouped = {index: [] for index in range(8)}
    for index in range(len(rows)):
        item = rows[index]
        grouped[int(item["oc_class"])].append(item)
    if total < 8:
        raise ValueError("test manifest must cover every OC class")
    base, remainder = divmod(total, 8)
    extra = set(sorted(grouped, key=lambda oc: _order_key(f"oc-{oc}", seed))[
        :remainder])
    counts = {oc: base + int(oc in extra) for oc in grouped}
    if any(len(grouped[oc]) < counts[oc] for oc in grouped):
        raise ValueError("insufficient stable-positive test records per OC class")
    selected = [item for oc in range(8) for item in sorted(
        grouped[oc], key=lambda row: _order_key(row["run_id"], seed))[:counts[oc]]]
    return {
        "protocol": "dispersion-test-v1", "selection_seed": seed,
        "source_commit": metadata["source_commit"],
        "data_protocol_version": metadata["data_protocol_version"],
        "measurement_version": metadata["measurement_version"],
        "run_ids": [row["run_id"] for row in selected],
        "payload_sha256": [row["payload_sha256"] for row in selected],
        "eligible_pool_count": len(rows),
        "eligible_oc_counts": {str(oc): len(grouped[oc]) for oc in grouped},
        "oc_counts": {str(oc): counts[oc] for oc in counts},
        "num_samples": 50, "seeds": [20261001, 20261002, 20261003],
        "error_threshold": 0.05, "separation": 0.025,
    }


def validate_freeze_manifest(manifest: dict, dataset_dir: Path) -> list[str]:
    expected = {
        "protocol": "dispersion-freeze-v1", "selection_seed": 20260927,
        "oc_counts": {str(i): 4 for i in range(8)},
        "num_samples": 50, "seeds": [20261001, 20261002, 20261003],
        "error_threshold": 0.05, "separation": 0.025,
    }
    if not isinstance(manifest, dict) or any(manifest.get(key) != value
                                             for key, value in expected.items()):
        raise ValueError("invalid frozen validation protocol")
    run_ids = manifest.get("run_ids")
    hashes = manifest.get("payload_sha256")
    if (not isinstance(run_ids, list) or not isinstance(hashes, list)
            or len(run_ids) != 32 or len(hashes) != len(run_ids)
            or any(not isinstance(run_id, str) for run_id in run_ids)
            or len(set(run_ids)) != len(run_ids)):
        raise ValueError("invalid frozen validation record list")
    canonical = build_validation_manifest(dataset_dir)
    if any(manifest.get(key) != canonical[key] for key in (
            "run_ids", "payload_sha256", "source_commit",
            "data_protocol_version", "measurement_version")):
        raise ValueError("invalid frozen validation record selection")
    return run_ids


def validate_test_manifest(manifest: dict, dataset_dir: Path) -> list[str]:
    canonical = build_test_manifest(dataset_dir)
    fixed = {
        "protocol": "dispersion-test-v1", "selection_seed": 20260929,
        "num_samples": 50, "seeds": [20261001, 20261002, 20261003],
        "error_threshold": 0.05, "separation": 0.025,
    }
    if not isinstance(manifest, dict) or any(manifest.get(key) != value
                                             for key, value in fixed.items()):
        raise ValueError("invalid frozen test protocol")
    run_ids = manifest.get("run_ids")
    hashes = manifest.get("payload_sha256")
    if (not isinstance(run_ids, list) or len(run_ids) != 50
            or not isinstance(hashes, list) or len(hashes) != len(run_ids)
            or any(not isinstance(run_id, str) for run_id in run_ids)
            or len(set(run_ids)) != len(run_ids)):
        raise ValueError("invalid frozen test record list")
    if manifest != canonical:
        raise ValueError("invalid frozen test record selection")
    return run_ids
