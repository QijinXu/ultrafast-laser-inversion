"""Evaluate frozen second-dataset inverse candidates by independent CNT simulation."""

import argparse
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from laser_inv.data.second_dataset_compatibility import direct_errors
from laser_inv.data.second_dataset_inverse import SecondDatasetInverseDataset
from laser_inv.evaluation.dispersion import summarize_candidate_set
from laser_inv.model.second_dataset_posterior import SecondDatasetPosterior
from laser_inv.physics.measurement_operators import osa_observation
from laser_inv.simulator.cnt_laser_torch import (
    CNTLaserConfig, CNTLaserPhysics, simulate_cnt_laser,
)


ERROR_NAMES = ("autocorrelation", "osa", "i0_time", "i0_spectrum",
               "width_time", "width_spectrum")
PARAMETER_RANGES = np.asarray([.05, .20, 20.0])
TUPLE_PHYSICS = {"beta2_ps2_m", "beta3_ps3_m", "gamma_W_inv_m", "group_indices"}


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (tuple, list)):
        return tuple(_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    return value


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_run_identity(checkpoint, test_manifest, source_manifest, *, model_type,
                       checkpoint_step, candidate_count, seeds, threshold):
    return {
        "checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_step": int(checkpoint_step),
        "model_type": model_type,
        "test_manifest_sha256": _sha256(test_manifest),
        "source_manifest_sha256": _sha256(source_manifest),
        "candidate_count": int(candidate_count),
        "seeds": [int(seed) for seed in seeds],
        "error_threshold": float(threshold),
        "evaluator_sha256": _sha256(__file__),
        "simulator_sha256": _sha256(ROOT / "laser_inv/simulator/cnt_laser_torch.py"),
    }


def _physics(record):
    values = dict(record.get("physics", {}))
    allowed = {field.name for field in fields(CNTLaserPhysics)}
    if set(values) != allowed:
        raise ValueError("record does not contain the exact frozen CNT physics")
    for name in TUPLE_PHYSICS:
        values[name] = tuple(values[name])
    return CNTLaserPhysics(**values)


def _config(record, seed):
    values = dict(record.get("simulation", {}))
    allowed = {field.name for field in fields(CNTLaserConfig)}
    if set(values) != allowed:
        raise ValueError("record does not contain the exact frozen CNT simulation config")
    values["seed"] = int(seed)
    return CNTLaserConfig(**values)


def _candidate_item(result, reference_wavelength_nm):
    required = {"time_ps", "time_power_W", "acf_average", "wavelength_nm",
                "spectrum_W_per_nm"}
    if not required.issubset(result):
        raise ValueError("CNT simulator result lacks formal physical curves")
    acf = result["acf_average"].to(torch.float64)
    acf = acf / acf.max().clamp_min(torch.finfo(acf.dtype).tiny)
    wavelength = result["wavelength_nm"].to(torch.float64)
    spectrum = result["spectrum_W_per_nm"].to(torch.float64)
    support = (wavelength >= 1545.0) & (wavelength <= 1585.0)
    osa_axis, osa, _ = osa_observation(wavelength[support], spectrum[support])
    time_axis = result["time_ps"].to(torch.float64) * 1e-12
    return {
        "time": (time_axis, acf, torch.ones_like(time_axis, dtype=torch.bool)),
        "spectrum": (osa_axis * 1e-9, osa,
                     torch.ones_like(osa_axis, dtype=torch.bool)),
        "physics": {
            "time_ps": result["time_ps"].to(torch.float64),
            "time_power_W": result["time_power_W"].to(torch.float64),
            "wavelength_nm": wavelength,
            "spectrum_W_per_nm": spectrum,
        },
        "reference_wavelength_nm": float(reference_wavelength_nm),
    }


def _failed_seed(seed, error):
    return {
        "seed": int(seed), "passed": False, "score": 1e6,
        "errors": {name: 1e6 for name in ERROR_NAMES},
        "stable_single_pulse": 0, "round_trips": 0,
        "failure_reasons": ["execution_failed"],
        "execution_failed": True, "error": f"{type(error).__name__}: {error}",
    }


def _seed_evaluation(parameters, output_fraction, target, record, seed, device,
                     threshold=.05, *, simulator=simulate_cnt_laser,
                     error_fn=direct_errors):
    try:
        physics = _physics(record)
        config = _config(record, seed)
        with torch.no_grad():
            result = simulator(
                torch.as_tensor(parameters, dtype=torch.float64, device=device),
                output_fraction=float(output_fraction), config=config,
                physics=physics, mode="adaptive")
        candidate = _candidate_item(result, physics.reference_wavelength_nm)
        errors = error_fn(target, candidate)
        if set(errors) != set(ERROR_NAMES) or not all(
                np.isfinite(value) and value >= 0 for value in errors.values()):
            raise ValueError("invalid six-error result")
        score = (errors["autocorrelation"] + errors["osa"]
                 + 4 * (errors["i0_time"] + errors["i0_spectrum"])
                 + errors["width_time"] + errors["width_spectrum"])
        diagnostics = result.get("diagnostics", {})
        stable = int(diagnostics.get("label", 0) == 1)
        return {
            "seed": int(seed), "passed": bool(
                stable and all(value <= threshold for value in errors.values())),
            "score": float(score),
            "errors": {name: float(errors[name]) for name in ERROR_NAMES},
            "stable_single_pulse": stable,
            "round_trips": int(result.get("round_trips", 0)),
            "failure_reasons": list(diagnostics.get("failure_reasons", [])),
        }
    except Exception as error:
        return _failed_seed(seed, error)


def aggregate_seed_evaluations(rows):
    if not rows or len(rows) % 2 != 1:
        raise ValueError("an odd non-empty seed set is required")
    successes = sum(bool(row["passed"]) for row in rows)
    return {
        "valid": successes >= len(rows) // 2 + 1,
        "successful_seeds": successes,
        "ranking_score": float(rows[0]["score"]),
        "physical_score": float(np.median([row["score"] for row in rows])),
        "errors": {name: float(np.median([row["errors"][name] for row in rows]))
                   for name in ERROR_NAMES},
    }


def _sample_candidates(model, item, candidate_count, device):
    return model.sample(_to_device(default_collate([item]), device), candidate_count)


def validate_existing_ledger(path, identity, *, position, case_id):
    ledger = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {**identity, "position": position, "case_id": case_id}
    if any(ledger.get(key) != value for key, value in expected.items()):
        raise ValueError(f"existing ledger identity mismatch: {path}")
    candidates = ledger.get("candidates", [])
    if len(candidates) != identity["candidate_count"] or any(
            [row.get("seed") for row in candidate.get("seeds", [])]
            != identity["seeds"] for candidate in candidates):
        raise ValueError(f"existing ledger is incomplete: {path}")
    return True


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                     suffix=".json", delete=False) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _load_target(dataset_dir, row):
    root = Path(dataset_dir)
    case_dir = root / "cases" / row["case_id"]
    record_path, payload_path = case_dir / "record.json", case_dir / "curves.npz"
    if (_sha256(record_path) != row["record_sha256"]
            or _sha256(payload_path) != row["payload_sha256"]):
        raise ValueError("frozen target record or payload hash mismatch")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if any(record.get(key) != row[key] for key in
           ("case_id", "configuration_id", "split", "output_fraction")):
        raise ValueError("frozen target row differs from source record")
    with np.load(payload_path, allow_pickle=False) as arrays:
        raw = {name: torch.as_tensor(np.array(arrays[name]), dtype=torch.float64)
               for name in ("time_ps", "time_power_W", "acf_average",
                            "wavelength_nm", "spectrum_W_per_nm")}
    acf = raw["acf_average"] / raw["acf_average"].max().clamp_min(1e-30)
    support = (raw["wavelength_nm"] >= 1545.0) & (raw["wavelength_nm"] <= 1585.0)
    osa_axis, osa, _ = osa_observation(
        raw["wavelength_nm"][support], raw["spectrum_W_per_nm"][support])
    reference = float(record["physics"]["reference_wavelength_nm"])
    target = {
        "time": (raw["time_ps"] * 1e-12, acf,
                 torch.ones_like(acf, dtype=torch.bool)),
        "spectrum": (osa_axis * 1e-9, osa, torch.ones_like(osa, dtype=torch.bool)),
        "physics": {name: raw[name] for name in (
            "time_ps", "time_power_W", "wavelength_nm", "spectrum_W_per_nm")},
        "reference_wavelength_nm": reference,
    }
    return record, target


def _validate_manifest(manifest, dataset_dir):
    source = Path(dataset_dir) / "manifest.json"
    rows = manifest.get("rows", [])
    if (manifest.get("protocol") != "second-dataset-test-v1"
            or manifest.get("source_manifest_sha256") != _sha256(source)
            or manifest.get("num_samples") != 50
            or manifest.get("seeds") != [20261001, 20261002, 20261003]
            or manifest.get("error_threshold") != .05
            or len(rows) != 50
            or [row.get("position") for row in rows] != list(range(50))
            or len({row.get("case_id") for row in rows}) != 50
            or len({row.get("configuration_id") for row in rows}) != 50
            or any(row.get("split") != "test" for row in rows)):
        raise ValueError("invalid frozen second-dataset test manifest")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-positions")
    parser.add_argument("--max-observations", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--num-candidates", type=int)
    parser.add_argument("--seeds")
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = _validate_manifest(manifest, args.dataset_dir)
    candidate_count = args.num_candidates or (2 if args.smoke else manifest["num_samples"])
    seeds = ([int(value) for value in args.seeds.split(",")] if args.seeds
             else manifest["seeds"][:1] if args.smoke else manifest["seeds"])
    if (candidate_count < 1 or not seeds or len(seeds) % 2 != 1
            or (not args.smoke and
                (candidate_count != manifest["num_samples"] or seeds != manifest["seeds"]))):
        raise ValueError("formal candidate settings must match the frozen manifest")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    model_type = metadata["model_type"]
    step = int(payload["step"])
    model = SecondDatasetPosterior(
        sigma_data=metadata["sigma_data"], model_type=model_type).to(args.device)
    model.load_state_dict(payload["model"])
    model.eval()
    identity = build_run_identity(
        args.checkpoint, args.manifest, args.dataset_dir / "manifest.json",
        model_type=model_type, checkpoint_step=step, candidate_count=candidate_count,
        seeds=seeds, threshold=manifest["error_threshold"])
    if (metadata.get("manifest_sha256") != identity["source_manifest_sha256"]
            or manifest.get("source_commit") is None):
        raise ValueError("checkpoint or source-code identity differs from frozen test inputs")

    positions = (list(range(50)) if args.manifest_positions is None else
                 [int(value) for value in args.manifest_positions.split(",")])
    if (not positions or len(positions) != len(set(positions))
            or any(position < 0 or position >= 50 for position in positions)):
        raise ValueError("manifest positions must be unique values in [0, 49]")
    if args.max_observations is not None:
        if args.max_observations < 1:
            raise ValueError("max observations must be positive")
        positions = positions[:args.max_observations]

    dataset = SecondDatasetInverseDataset(args.dataset_dir, "test")
    dataset_by_case = {record["case_id"]: dataset[index]
                       for index, (record, _) in enumerate(dataset.rows)}
    source_manifest = json.loads(
        (args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    oc_categories = source_manifest["oc_categories"]
    for position in positions:
        row = rows[position]
        output = args.output_dir / f"observation_{position:04d}_{row['case_id']}.json"
        if output.exists():
            validate_existing_ledger(
                output, identity, position=position, case_id=row["case_id"])
            continue
        record, target = _load_target(args.dataset_dir, row)
        item = dataset_by_case.get(row["case_id"])
        if item is None or item["payload_sha256"] != row["payload_sha256"]:
            raise ValueError("frozen target is absent from the positive test dataset")
        torch.manual_seed(int(manifest["selection_seed"]) + position)
        if args.device.startswith("cuda"):
            torch.cuda.manual_seed_all(int(manifest["selection_seed"]) + position)
        with torch.no_grad():
            generated = _sample_candidates(model, item, candidate_count, args.device)
        parameters = generated["parameters"][0].double().cpu().numpy()
        classes = generated["oc_class"][0].cpu().numpy()
        candidates = []
        for candidate, oc_class in zip(parameters, classes):
            output_fraction = float(oc_categories[int(oc_class)])
            seed_rows = [_seed_evaluation(
                candidate, output_fraction, target, record, seed, args.device,
                manifest["error_threshold"]) for seed in seeds]
            candidates.append({
                "parameters": candidate.tolist(), "oc_class": int(oc_class),
                "output_fraction": output_fraction, "seeds": seed_rows,
                **aggregate_seed_evaluations(seed_rows),
            })
        summary = summarize_candidate_set(
            parameters, classes,
            target_parameters=item["parameters"].numpy(),
            target_oc_class=int(item["oc_class"]),
            valid=[row["valid"] for row in candidates],
            physical_score=[row["physical_score"] for row in candidates],
            ranking_score=[row["ranking_score"] for row in candidates],
            errors={name: [row["errors"][name] for row in candidates]
                    for name in ERROR_NAMES},
            parameter_ranges=PARAMETER_RANGES,
        )
        _atomic_json(output, {
            **identity, "evaluation_mode": "smoke" if args.smoke else "formal",
            "position": position, "case_id": row["case_id"],
            "configuration_id": row["configuration_id"],
            "payload_sha256": row["payload_sha256"],
            "record_sha256": row["record_sha256"],
            "reference_wavelength_nm": target["reference_wavelength_nm"],
            "target_parameters": item["parameters"].tolist(),
            "target_oc_class": int(item["oc_class"]),
            "target_output_fraction": float(record["output_fraction"]),
            "frozen_hidden_physics": record["physics"],
            "frozen_simulation_config": record["simulation"],
            "candidates": candidates, "summary": summary,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
