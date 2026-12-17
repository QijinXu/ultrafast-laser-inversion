"""Independently verify fixed-N long-cavity inverse candidates with Laser_S."""

import argparse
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

from laser_inv.data.dispersion_design import OUTPUT_FRACTIONS
from laser_inv.data.dispersion_inverse import DispersionInverseDataset
from laser_inv.evaluation.dispersion import summarize_candidate_set
from laser_inv.evaluation.dispersion_freeze import (
    validate_freeze_manifest, validate_test_manifest)
from laser_inv.model.dispersion_posterior import DispersionPosterior
from laser_inv.physics.measurement_operators import (
    gaussian_intensity_autocorrelation, osa_observation)
from laser_inv.physics.observables import sech_observables
from laser_inv.simulator.dispersion_laser import simulate_dispersion_laser
from scripts.train_dispersion_inverse import _to_device


ERROR_NAMES = ("autocorrelation", "osa", "i0_time", "i0_spectrum",
               "width_time", "width_spectrum")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_sha256(manifest):
    if "_manifest_sha256" in manifest:
        return manifest["_manifest_sha256"]
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def manifest_dataset_split(manifest):
    protocol = manifest.get("protocol")
    if protocol == "dispersion-freeze-v1":
        return "validation"
    if protocol == "dispersion-test-v1":
        return "test"
    raise ValueError("unsupported evaluation manifest protocol")


def resolve_observations(dataset, *, manifest=None, indices=None,
                         max_observations=None, manifest_positions=None):
    if manifest is not None and indices is not None:
        raise ValueError("manifest and indices are mutually exclusive")
    if manifest is None:
        resolved = list(indices if indices is not None else range(min(4, len(dataset))))
    else:
        locations = {}
        for index in range(len(dataset)):
            run_id = dataset[index]["run_id"]
            if run_id in locations:
                raise ValueError(f"duplicate dataset run_id {run_id}")
            locations[run_id] = index
        missing = [run_id for run_id in manifest["run_ids"] if run_id not in locations]
        if missing:
            raise ValueError(f"missing manifest run_id {missing[0]}")
        resolved = [locations[run_id] for run_id in manifest["run_ids"]]
    if manifest_positions is not None:
        if manifest is None:
            raise ValueError("manifest_positions requires a manifest")
        if max_observations is not None:
            raise ValueError("manifest_positions and max_observations are mutually exclusive")
        if (not manifest_positions
                or any(type(position) is not int for position in manifest_positions)
                or len(set(manifest_positions)) != len(manifest_positions)
                or any(position < 0 or position >= len(resolved)
                       for position in manifest_positions)):
            raise ValueError("manifest_positions must be unique available positions")
        resolved = [resolved[position] for position in manifest_positions]
    if max_observations is not None:
        if (isinstance(max_observations, bool) or max_observations < 1
                or max_observations > len(resolved)):
            raise ValueError("max_observations must select an available prefix")
        resolved = resolved[:max_observations]
    return resolved


def _assert_finite(value):
    if isinstance(value, dict):
        if value.get("execution_failed"):
            raise ValueError("failed candidate evaluation record")
        for child in value.values():
            _assert_finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _assert_finite(child)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not np.isfinite(value):
            raise ValueError("non-finite candidate evaluation record")


def summarize_checkpoint_directory(path: Path, manifest: dict) -> dict:
    path = Path(path)
    digest = manifest_sha256(manifest)
    ledgers = []
    for position, (run_id, payload_hash) in enumerate(zip(
            manifest["run_ids"], manifest["payload_sha256"])):
        ledger_path = path / f"observation_{position:04d}_{run_id}.json"
        if not ledger_path.is_file():
            raise ValueError("complete checkpoint directory required")
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if any((ledger.get("run_id") != run_id,
                ledger.get("payload_sha256") != payload_hash,
                ledger.get("manifest_sha256") != digest)):
            raise ValueError("ledger identity mismatch")
        ledgers.append(ledger)
    if len(list(path.glob("observation_*.json"))) != len(ledgers):
        raise ValueError("complete checkpoint directory must contain exact ledgers")
    if not ledgers:
        raise ValueError("frozen checkpoint directory requires manifest ledgers")
    checkpoint_hashes = {row.get("checkpoint_sha256") for row in ledgers}
    steps = {row.get("checkpoint_step") for row in ledgers}
    model_types = {row.get("model_type") for row in ledgers}
    if (len(checkpoint_hashes) != 1 or len(steps) != 1 or len(model_types) != 1
            or not isinstance(next(iter(checkpoint_hashes)), str)
            or len(next(iter(checkpoint_hashes))) != 64):
        raise ValueError("ledger checkpoint identity mismatch")
    sample_count = int(manifest["num_samples"])
    expected_seeds = manifest.get("seeds")
    for row in ledgers:
        summary = row.get("summary", {})
        if (summary.get("candidate_count") != sample_count
                or len(row.get("candidates", [])) != sample_count
                or len(row.get("parameters", [])) != sample_count
                or len(row.get("oc_class", [])) != sample_count
                or (expected_seeds is not None and row.get("seeds") != expected_seeds)):
            raise ValueError("incomplete candidate ledger")
        if expected_seeds is not None:
            for candidate in row["candidates"]:
                seed_rows = candidate.get("seeds")
                seed_ids = ([seed_row.get("seed") for seed_row in seed_rows]
                            if isinstance(seed_rows, list)
                            and all(isinstance(seed_row, dict) for seed_row in seed_rows)
                            else [])
                if (not isinstance(seed_rows, list)
                        or len(seed_rows) != len(expected_seeds)
                        or len(seed_ids) != len(seed_rows)
                        or any(type(seed_id) is not int for seed_id in seed_ids)
                        or set(seed_ids) != set(expected_seeds)):
                    raise ValueError("incomplete candidate seed evaluations")
                for seed_row in seed_rows:
                    errors = seed_row.get("errors")
                    if (not {"score", "errors", "passed", "stable_single_pulse",
                             "round_trips"}.issubset(seed_row)
                            or not isinstance(seed_row["score"], (int, float))
                            or isinstance(seed_row["score"], bool)
                            or not np.isfinite(seed_row["score"])
                            or not isinstance(errors, dict)
                            or any(name not in errors
                                   or not isinstance(errors[name], (int, float))
                                   or isinstance(errors[name], bool)
                                   or not np.isfinite(errors[name])
                                   for name in ERROR_NAMES)):
                        raise ValueError("incomplete candidate seed evaluation")
        _assert_finite(row)
    if len(ledgers) != len(manifest["run_ids"]):
        raise ValueError("frozen checkpoint directory requires manifest ledgers")
    summaries = [row["summary"] for row in ledgers]
    attempts = len(ledgers) * sample_count
    valid_candidates = sum(row["physical_valid_candidate_count"] for row in summaries)
    coverage_count = sum(row["supervised_configuration_coverage_5pct"]
                         for row in summaries)
    success_1_count = sum(row["observation_success_at_least_1"] for row in summaries)
    success_3_count = sum(row["observation_success_at_least_3"] for row in summaries)
    ranked_valid_count = sum(row["ranked_first"]["valid"] for row in summaries)
    separated_counts = [row["separated_valid_configuration_count"]
                        for row in summaries]
    best_scores = [min(candidate["physical_score"] for candidate in row["candidates"])
                   for row in ledgers]
    return {
        "complete": True, "finite": True, "observations": len(ledgers),
        "candidate_attempts": attempts, "valid_candidates": valid_candidates,
        "coverage_5pct_count": coverage_count,
        "coverage_5pct": coverage_count / len(ledgers),
        "success_1_count": success_1_count,
        "success_1": success_1_count / len(ledgers),
        "success_3_count": success_3_count,
        "success_3": success_3_count / len(ledgers),
        "separated_valid_total": sum(separated_counts),
        "median_separated": float(np.median(separated_counts)),
        "valid_rate": valid_candidates / attempts,
        "ranked_valid_count": ranked_valid_count,
        "ranked_valid_rate": ranked_valid_count / len(ledgers),
        "median_best_score": float(np.median(best_scores)),
        "step": next(iter(steps)), "model_type": next(iter(model_types)),
        "checkpoint_sha256": next(iter(checkpoint_hashes)),
        "manifest_sha256": digest,
    }


def aggregate_seed_evaluations(rows):
    if any(row.get("execution_failed") for row in rows):
        raise RuntimeError(next(row.get("error", "execution failure") for row in rows
                                if row.get("execution_failed")))
    if not rows:
        raise ValueError("at least one evaluation seed is required")
    successful = sum(bool(row["passed"]) for row in rows)
    return {
        "valid": successful >= (len(rows) // 2 + 1),
        "successful_seeds": successful,
        "ranking_score": float(rows[0]["score"]),
        "physical_score": float(np.median([row["score"] for row in rows])),
        "errors": {name: float(np.median([row["errors"][name] for row in rows]))
                   for name in rows[0]["errors"]},
    }


def _weights(axis):
    spacing = torch.diff(axis).abs()
    return torch.cat((spacing[:1] / 2,
                      (spacing[:-1] + spacing[1:]) / 2,
                      spacing[-1:] / 2))


def _relative_l2(axis, predicted, target):
    weights = _weights(axis)
    return torch.sqrt((weights * (predicted-target).square()).sum()
                      / (weights * target.square()).sum().clamp_min(1e-30))


def _relative(predicted, target):
    return (predicted-target).abs() / target.abs().clamp_min(1e-30)


def _fit(axis, curve, *, center=None):
    return sech_observables(axis, curve, torch.ones_like(axis, dtype=torch.bool),
                            center=center)


def _seed_evaluation(parameters, oc_class, target, seed, device, threshold=.05):
    result = simulate_dispersion_laser(
        torch.as_tensor(parameters, dtype=torch.float64, device=device),
        output_fraction=OUTPUT_FRACTIONS[int(oc_class)], seed=seed, device=device)
    if not result.get("curves_available", True):
        errors = {name: 1e6 for name in ERROR_NAMES}
        return {"seed": int(seed), "passed": False, "score": 1e6, "errors": errors,
                "stable_single_pulse": 0, "round_trips": result["round_trips"]}

    ac_axis, ac = gaussian_intensity_autocorrelation(
        result["time_ps"], result["time_power_W"])
    osa_axis, osa, _ = osa_observation(
        result["wavelength_nm"], result["spectrum_W_per_nm"])
    target_ac_axis, target_ac, _ = target["time"]
    target_osa_axis, target_osa, _ = target["spectrum"]
    ac_axis, osa_axis = ac_axis * 1e-12, osa_axis * 1e-9
    if not (torch.allclose(ac_axis, target_ac_axis.to(ac_axis), rtol=1e-5, atol=1e-12)
            and torch.allclose(osa_axis, target_osa_axis.to(osa_axis), rtol=1e-5,
                               atol=1e-12)):
        raise ValueError("candidate and target measurement axes differ")

    reference_nm = 1565.4
    physics = target["physics"]
    candidate_time = _fit(result["time_ps"] * 1e-12, result["time_power_W"])
    target_time = _fit(physics["time_ps"] * 1e-12, physics["time_power_W"])
    candidate_spectrum = _fit(result["wavelength_nm"] * 1e-9,
                              result["spectrum_W_per_nm"], center=reference_nm * 1e-9)
    target_spectrum = _fit(physics["wavelength_nm"] * 1e-9,
                           physics["spectrum_W_per_nm"], center=reference_nm * 1e-9)
    candidate_ac = _fit(ac_axis, ac)
    target_ac_fit = _fit(target_ac_axis.to(ac_axis), target_ac.to(ac))
    candidate_osa = _fit(osa_axis, osa, center=reference_nm * 1e-9)
    target_osa_fit = _fit(target_osa_axis.to(osa_axis), target_osa.to(osa),
                          center=reference_nm * 1e-9)
    errors = {
        "autocorrelation": float(_relative_l2(ac_axis, ac, target_ac.to(ac))),
        "osa": float(_relative_l2(osa_axis, osa, target_osa.to(osa))),
        "i0_time": float(_relative(candidate_time["i0"], target_time["i0"])),
        "i0_spectrum": float(_relative(candidate_spectrum["i0"],
                                       target_spectrum["i0"])),
        "width_time": float(_relative(candidate_ac["fwhm"], target_ac_fit["fwhm"])),
        "width_spectrum": float(_relative(candidate_osa["fwhm"],
                                           target_osa_fit["fwhm"])),
    }
    score = (errors["autocorrelation"] + errors["osa"]
             + 4 * (errors["i0_time"] + errors["i0_spectrum"])
             + errors["width_time"] + errors["width_spectrum"])
    passed = bool(result.get("stable_single_pulse", 0)
                  and all(value <= threshold for value in errors.values()))
    return {"seed": int(seed), "passed": passed, "score": score, "errors": errors,
            "stable_single_pulse": int(result.get("stable_single_pulse", 0)),
            "round_trips": int(result["round_trips"])}


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".json",
                                     encoding="utf-8", delete=False) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--manifest", type=Path)
    selection.add_argument("--indices")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--seeds")
    parser.add_argument("--max-observations", type=int)
    parser.add_argument("--manifest-positions")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_hash = _sha256(args.checkpoint)
    metadata = payload["metadata"]
    model = DispersionPosterior(metadata["model_type"], metadata["sigma_data"]).to(args.device)
    model.load_state_dict(payload["model"])
    model.eval()
    manifest = None
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        split = manifest_dataset_split(manifest)
        if split == "validation":
            validate_freeze_manifest(manifest, args.dataset_dir)
        else:
            validate_test_manifest(manifest, args.dataset_dir)
        if (args.num_samples is not None and args.num_samples != manifest["num_samples"]
                or args.seeds is not None and
                [int(value) for value in args.seeds.split(",")] != manifest["seeds"]):
            raise ValueError("CLI candidate settings differ from frozen manifest")
        num_samples = manifest["num_samples"]
        seeds = manifest["seeds"]
        threshold = manifest["error_threshold"]
        separation = manifest["separation"]
        manifest_hash = _sha256(args.manifest)
        manifest["_manifest_sha256"] = manifest_hash
    else:
        split = "validation"
        num_samples = args.num_samples if args.num_samples is not None else 50
        seeds = ([int(value) for value in args.seeds.split(",")] if args.seeds
                 else [20261001, 20261002, 20261003])
        threshold, separation, manifest_hash = .05, .025, None
    dataset = DispersionInverseDataset(
        args.dataset_dir, split, include_physics=True)
    if len(seeds) % 2 != 1 or num_samples < 1:
        raise ValueError("use a positive candidate count and an odd number of seeds")
    requested = ([int(value) for value in args.indices.split(",")]
                 if args.indices is not None else None)
    manifest_positions = ([int(value) for value in args.manifest_positions.split(",")]
                          if args.manifest_positions is not None else None)
    indices = resolve_observations(
        dataset, manifest=manifest, indices=requested,
        max_observations=args.max_observations,
        manifest_positions=manifest_positions)
    positions = (manifest_positions if manifest_positions is not None
                 else range(len(indices)))
    for position, index in zip(positions, indices):
        item = dataset[index]
        run_id = item["run_id"]
        output = (args.output_dir / f"observation_{position:04d}_{run_id}.json"
                  if manifest else args.output_dir / f"observation_{index:04d}.json")
        identity = {"run_id": run_id, "payload_sha256": item["payload_sha256"],
                    "manifest_sha256": manifest_hash,
                    "checkpoint_sha256": checkpoint_hash}
        if output.exists():
            existing = json.loads(output.read_text(encoding="utf-8"))
            if any(existing.get(key) != value for key, value in identity.items()):
                raise ValueError(f"existing ledger identity mismatch: {output}")
            continue
        item = _to_device(item, args.device)
        torch.manual_seed(20260924 + index)
        with torch.no_grad():
            candidates = model.sample(default_collate([item]), num_samples)
        parameters = candidates["parameters"][0].double().cpu().numpy()
        classes = candidates["oc_class"][0].cpu().numpy()
        evaluated = []
        for candidate, oc_class in zip(parameters, classes):
            rows = [_seed_evaluation(candidate, oc_class, item, seed, args.device,
                                     threshold)
                    for seed in seeds]
            evaluated.append({**aggregate_seed_evaluations(rows), "seeds": rows})
        errors = {name: np.array([row["errors"][name] for row in evaluated])
                  for name in ERROR_NAMES}
        summary = summarize_candidate_set(
            parameters, classes,
            target_parameters=item["parameters"].cpu().numpy(),
            target_oc_class=int(item["oc_class"]),
            valid=np.array([row["valid"] for row in evaluated]),
            physical_score=np.array([row["physical_score"] for row in evaluated]),
            ranking_score=np.array([row["ranking_score"] for row in evaluated]),
            errors=errors, parameter_ranges=np.array([2., 2., 70.]),
            separation=separation)
        _atomic_json(output, {**identity, "checkpoint_step": int(payload["step"]),
                              "model_type": metadata["model_type"],
                              "observation_index": index,
                              "manifest_position": position if manifest else None,
                              "seeds": seeds,
                              "summary": summary,
                              "parameters": parameters.tolist(),
                              "oc_class": classes.tolist(),
                              "candidates": evaluated})
        print(json.dumps({"observation_index": index, "run_id": run_id, **summary},
                         sort_keys=True),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
