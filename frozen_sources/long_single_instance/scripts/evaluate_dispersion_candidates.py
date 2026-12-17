"""Independently verify fixed-N long-cavity inverse candidates with Laser_S."""

import argparse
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
from laser_inv.model.dispersion_posterior import DispersionPosterior
from laser_inv.physics.measurement_operators import (
    gaussian_intensity_autocorrelation, osa_observation)
from laser_inv.physics.observables import sech_observables
from laser_inv.simulator.dispersion_laser import simulate_dispersion_laser
from scripts.train_dispersion_inverse import _to_device


ERROR_NAMES = ("autocorrelation", "osa", "i0_time", "i0_spectrum",
               "width_time", "width_spectrum")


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


def _seed_evaluation(parameters, oc_class, target, seed, device):
    result = simulate_dispersion_laser(
        torch.as_tensor(parameters, dtype=torch.float64, device=device),
        output_fraction=OUTPUT_FRACTIONS[int(oc_class)], seed=seed, device=device)
    if not result.get("curves_available", True):
        errors = {name: 1e6 for name in ERROR_NAMES}
        return {"passed": False, "score": 1e6, "errors": errors,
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
                  and all(value <= .05 for value in errors.values()))
    return {"passed": passed, "score": score, "errors": errors,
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
    parser.add_argument("--indices", default="0,1,2,3")
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--seeds", default="20261001,20261002,20261003")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    indices = [int(value) for value in args.indices.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    if len(seeds) % 2 != 1 or args.num_samples < 1:
        raise ValueError("use a positive candidate count and an odd number of seeds")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    model = DispersionPosterior(metadata["model_type"], metadata["sigma_data"]).to(args.device)
    model.load_state_dict(payload["model"])
    model.eval()
    dataset = DispersionInverseDataset(args.dataset_dir, "validation", include_physics=True)
    for index in indices:
        output = args.output_dir / f"observation_{index:04d}.json"
        if output.exists():
            continue
        item = _to_device(dataset[index], args.device)
        torch.manual_seed(20260924 + index)
        with torch.no_grad():
            candidates = model.sample(default_collate([item]), args.num_samples)
        parameters = candidates["parameters"][0].double().cpu().numpy()
        classes = candidates["oc_class"][0].cpu().numpy()
        evaluated = []
        for candidate, oc_class in zip(parameters, classes):
            rows = [_seed_evaluation(candidate, oc_class, item, seed, args.device)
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
            errors=errors, parameter_ranges=np.array([2., 2., 70.]))
        _atomic_json(output, {"checkpoint_step": int(payload["step"]),
                              "model_type": metadata["model_type"],
                              "observation_index": index, "seeds": seeds,
                              "summary": summary,
                              "parameters": parameters.tolist(),
                              "oc_class": classes.tolist(),
                              "candidates": evaluated})
        print(json.dumps({"observation_index": index, **summary}, sort_keys=True),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
