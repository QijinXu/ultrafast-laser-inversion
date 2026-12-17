"""Atomic storage for one differentiable-Torch Laser_S run."""

from dataclasses import asdict, replace
import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from laser_inv.data.adjustable import OC_FRACTIONS, configuration_id, valid_lengths
from laser_inv.data.raw_store import (
    ResumeMismatchError, _atomic_json, _atomic_npz, _canonical_json, _file_sha256,
)
from laser_inv.model.adjustable import reference_physics
from laser_inv.simulator.laser_s_torch import LaserSConfig, simulate_laser_s
from laser_inv.simulator.single_pulse import (
    DATA_PROTOCOL_VERSION, DIAGNOSTIC_VERSION, GRADIENT_MODE, DiagnosticRules,
    protocol_sha256,
)


UNITS = {
    "time_ps": "ps",
    "wavelength_nm": "nm",
    "time_power_W": "W",
    "spectrum_fft_raw": "FFT power",
    "spectrum_W_per_nm": "W/nm",
    "final_stable_field": "sqrt(W)",
    "final_rng_state": "torch_rng_state_uint8",
}


def _validate(configuration, seed, config, rules, source_commit):
    if not isinstance(configuration, Mapping):
        raise TypeError("configuration must be a mapping")
    try:
        lengths = tuple(float(value) for value in configuration["lengths_m"])
        oc_class = configuration["oc_class"]
        oc_fraction = float(configuration["oc_fraction"])
        identity = configuration["configuration_id"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("incomplete single-pulse configuration") from exc
    if (type(oc_class) is not int or not 0 <= oc_class < len(OC_FRACTIONS) or
            oc_fraction != OC_FRACTIONS[oc_class] or not valid_lengths(lengths) or
            identity != configuration_id(lengths, oc_class)):
        raise ValueError("configuration identity, lengths or OC class is invalid")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(config, LaserSConfig) or not isinstance(rules, DiagnosticRules):
        raise TypeError("config and rules must use Laser_S dataclasses")
    if not isinstance(source_commit, str) or not source_commit.strip():
        raise ValueError("source_commit must be explicit")
    return lengths, oc_class, oc_fraction, identity


def _identity(metadata):
    return _canonical_json({key: metadata[key] for key in (
        "configuration_id", "lengths_m", "oc_class", "oc_fraction", "seed",
        "source_commit", "simulation_config", "physics", "diagnostic_version",
        "diagnostic_rules", "data_protocol_version", "data_protocol_sha256",
        "intended_training_gradient_mode", "averaging_window",
    )})


def generate_single_pulse_run(configuration, seed, output_dir, *, config,
                              rules=DiagnosticRules(), source_commit, device="cpu"):
    """Run and atomically persist one configuration/seed; never enumerate a dataset."""
    lengths, oc_class, oc_fraction, identity = _validate(
        configuration, seed, config, rules, source_commit)
    device = torch.device(device)
    run_config = replace(config, seed=seed)
    physics = reference_physics()[oc_class]
    stem = f"{identity}-{seed}"
    root = Path(output_dir)
    raw_path = root / "raw" / f"{stem}.npz"
    json_path = root / "records" / f"{stem}.json"
    simulator_path = Path(__file__).resolve().parents[1] / "simulator" / "laser_s_torch.py"
    base = {
        "configuration_id": identity,
        "lengths_m": list(lengths),
        "oc_class": oc_class,
        "oc_fraction": oc_fraction,
        "seed": seed,
        "source_commit": source_commit,
        "simulator_sha256": hashlib.sha256(simulator_path.read_bytes()).hexdigest(),
        "simulation_config": asdict(run_config),
        "physics": asdict(physics),
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "diagnostic_rules": asdict(rules),
        "data_protocol_version": DATA_PROTOCOL_VERSION,
        "data_protocol_sha256": protocol_sha256(),
        "intended_training_gradient_mode": GRADIENT_MODE,
        "averaging_window": run_config.average_round_trips,
        "units": UNITS,
        "relative_json": json_path.relative_to(root).as_posix(),
    }
    if json_path.exists():
        import json
        stored = json.loads(json_path.read_text(encoding="utf-8"))
        if _identity(stored) != _identity(base):
            raise ResumeMismatchError("existing run identity mismatch")
        if stored.get("status") == "completed":
            relative = stored.get("relative_npz")
            if relative is None and stored.get("curves_available") is False:
                return {**stored, "status": "verified_skip"}
            if not relative or not raw_path.is_file() or relative != raw_path.relative_to(root).as_posix():
                raise ResumeMismatchError("existing completed run is missing its NPZ")
            digest = _file_sha256(raw_path)
            if digest != stored.get("file_sha256"):
                raise ResumeMismatchError("existing run hash mismatch")
            return {**stored, "status": "verified_skip"}
    try:
        with torch.no_grad():
            result = simulate_laser_s(
                torch.tensor(lengths, dtype=torch.float64, device=device),
                run_config, physics, mode="adaptive", diagnostic_rules=rules,
            )
    except (RuntimeError, FloatingPointError) as exc:
        _atomic_json(json_path, {
            **base, "status": "execution_failed", "error_type": type(exc).__name__,
            "error": str(exc), "relative_npz": None,
        })
        raise
    completed = {
        **base,
        "status": "completed",
        "actual_round_trips": result["round_trips"],
        "convergence_round_trip": result.get("convergence_round_trip"),
        "statistical_steady_state_verified": bool(
            result.get("statistical_steady_state_verified", False)),
        "diagnostic_horizon_valid": result["diagnostic_horizon_valid"],
        "stable_single_pulse": result["stable_single_pulse"],
        "diagnostics": result["diagnostics"],
        "convergence": result.get("convergence"),
        "convergence_checks": result.get("convergence_checks", []),
        "noise_draws_consumed": result["noise_draws_consumed"],
        "curves_available": result.get("curves_available", True),
        "relative_npz": None,
    }
    if result.get("curves_available", True):
        payload = {name: result["final_field" if name == "final_stable_field" else name]
                   .detach().cpu().numpy() for name in UNITS}
        payload["lengths_m"] = np.asarray(lengths, dtype=np.float64)
        payload["metadata_json"] = np.array(_canonical_json(base))
        _atomic_npz(raw_path, payload)
        completed["relative_npz"] = raw_path.relative_to(root).as_posix()
        completed["file_sha256"] = _file_sha256(raw_path)
    _atomic_json(json_path, completed)
    return completed
