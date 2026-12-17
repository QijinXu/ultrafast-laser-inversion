"""Atomic storage for one long-cavity four-parameter simulation."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from laser_inv.data.raw_store import (
    ResumeMismatchError,
    _atomic_json,
    _atomic_npz,
    _canonical_json,
    _file_sha256,
)
from laser_inv.physics.measurement_operators import (
    gaussian_intensity_autocorrelation,
    osa_observation,
)
from laser_inv.simulator.dispersion_laser import (
    DispersionLaserConfig,
    simulate_dispersion_laser,
    simulate_dispersion_laser_oc_batch,
)


DATA_PROTOCOL_VERSION = "dispersion-laser-four-parameter-v1"
BATCH_DATA_PROTOCOL_VERSION = "dispersion-laser-four-parameter-oc-batch-v2"
MEASUREMENT_VERSION = "gaussian-ac-osa-0p2nm-v1"


def _identity(record):
    keys = ("configuration_id", "seed", "source_commit", "simulator_sha256",
            "matlab_source_sha256", "simulation_config",
            "data_protocol_version", "measurement_version")
    values = {key: record[key] for key in keys}
    if "batch_engine_sha256" in record:
        values["batch_engine_sha256"] = record["batch_engine_sha256"]
    return _canonical_json(values)


def generate_dispersion_run(configuration, seed, output_dir, *, config,
                            source_commit, device="cpu"):
    required = ("configuration_id", "edf_length_m", "smf_length_m", "pump_mW",
                "oc_class", "output_fraction", "split")
    if any(key not in configuration for key in required):
        raise ValueError("incomplete dispersion configuration")
    if type(seed) is not int or seed < 0 or not source_commit:
        raise ValueError("explicit nonnegative seed and source commit required")
    root = Path(output_dir)
    stem = f"{configuration['configuration_id']}-{seed}"
    raw_path = root / "raw" / f"{stem}.npz"
    json_path = root / "records" / f"{stem}.json"
    project_root = Path(__file__).resolve().parents[2]
    simulator_path = project_root / "laser_inv/simulator/dispersion_laser.py"
    source_path = project_root / "legacy/dispersion_laser_s/Laser_S.m"
    base = {
        **configuration,
        "seed": seed,
        "source_commit": source_commit,
        "simulator_sha256": _file_sha256(simulator_path),
        "matlab_source_sha256": _file_sha256(source_path),
        "simulation_config": asdict(config),
        "data_protocol_version": DATA_PROTOCOL_VERSION,
        "measurement_version": MEASUREMENT_VERSION,
        "relative_json": json_path.relative_to(root).as_posix(),
    }
    if json_path.exists():
        stored = json.loads(json_path.read_text(encoding="utf-8"))
        if _identity(stored) != _identity(base):
            raise ResumeMismatchError("existing dispersion run identity mismatch")
        if stored.get("status") == "completed":
            if stored.get("curves_available") is False and stored.get("relative_npz") is None:
                return {**stored, "status": "verified_skip"}
            if (stored.get("relative_npz") != raw_path.relative_to(root).as_posix()
                    or not raw_path.is_file()
                    or _file_sha256(raw_path) != stored.get("file_sha256")):
                raise ResumeMismatchError("completed dispersion run payload mismatch")
            return {**stored, "status": "verified_skip"}

    parameters = torch.tensor([
        configuration["edf_length_m"], configuration["smf_length_m"],
        configuration["pump_mW"]], dtype=torch.float64, device=device)
    try:
        result = simulate_dispersion_laser(
            parameters, output_fraction=configuration["output_fraction"], config=config,
            seed=seed, device=device)
        if result.get("curves_available", True):
            ac_delay, autocorrelation = gaussian_intensity_autocorrelation(
                result["time_ps"], result["time_power_W"])
            osa_wavelength, osa_linear, osa_db = osa_observation(
                result["wavelength_nm"], result["spectrum_W_per_nm"])
    except (RuntimeError, FloatingPointError, ValueError) as exc:
        _atomic_json(json_path, {**base, "status": "execution_failed",
            "error_type": type(exc).__name__, "error": str(exc), "relative_npz": None})
        raise

    completed = {
        **base,
        "status": "completed",
        "actual_round_trips": result["round_trips"],
        "convergence_round_trip": result.get("convergence_round_trip"),
        "statistical_steady_state_verified": bool(
            result.get("statistical_steady_state_verified", False)),
        "stable_single_pulse": int(result.get("stable_single_pulse", 0)),
        "diagnostics": result.get("diagnostics", {}),
        "repetition_MHz": result["repetition_MHz"],
        "averaging_window": config.average_round_trips,
        "curves_available": result.get("curves_available", True),
        "relative_npz": None,
    }
    if not completed["curves_available"]:
        _atomic_json(json_path, completed)
        return completed

    tensor_names = (
        "time_ps", "time_power_W", "wavelength_nm", "spectrum_W_per_nm",
        "spectrum_fft_raw", "final_field", "final_rng_state")
    payload = {name: result[name].detach().cpu().numpy() for name in tensor_names}
    payload.update({
        "ac_delay_ps": ac_delay.detach().cpu().numpy(),
        "autocorrelation": autocorrelation.detach().cpu().numpy(),
        "osa_wavelength_nm": osa_wavelength.detach().cpu().numpy(),
        "osa_linear_relative": osa_linear.detach().cpu().numpy(),
        "osa_relative_dB": osa_db.detach().cpu().numpy(),
        "parameters": parameters.detach().cpu().numpy(),
        "metadata_json": np.array(_canonical_json(base)),
    })
    _atomic_npz(raw_path, payload)
    completed["relative_npz"] = raw_path.relative_to(root).as_posix()
    completed["file_sha256"] = _file_sha256(raw_path)
    _atomic_json(json_path, completed)
    return completed


def generate_dispersion_oc_group(configurations, seed, output_dir, *, config,
                                 source_commit, device="cpu"):
    """Generate one common-noise OC group and atomically store each class."""
    required = ("configuration_id", "edf_length_m", "smf_length_m", "pump_mW",
                "oc_class", "output_fraction", "split")
    configurations = list(configurations)
    if (not configurations or type(seed) is not int or seed < 0 or not source_commit
            or any(any(key not in row for key in required) for row in configurations)):
        raise ValueError("complete configurations, seed and source commit required")
    shared = ("continuous_point_id", "edf_length_m", "smf_length_m", "pump_mW", "split")
    if any(tuple(row.get(key) for key in shared)
           != tuple(configurations[0].get(key) for key in shared)
           for row in configurations[1:]):
        raise ValueError("OC batch must share point, lengths, pump and split")
    if len({row["oc_class"] for row in configurations}) != len(configurations):
        raise ValueError("OC batch classes must be unique")

    root = Path(output_dir)
    project_root = Path(__file__).resolve().parents[2]
    simulator_path = project_root / "laser_inv/simulator/dispersion_laser.py"
    engine_path = project_root / "laser_inv/simulator/laser_s_oc_batch.py"
    source_path = project_root / "legacy/dispersion_laser_s/Laser_S.m"
    pending, records = [], {}
    for row in configurations:
        stem = f"{row['configuration_id']}-{seed}"
        raw_path = root / "raw" / f"{stem}.npz"
        json_path = root / "records" / f"{stem}.json"
        base = {
            **row, "seed": seed, "source_commit": source_commit,
            "simulator_sha256": _file_sha256(simulator_path),
            "batch_engine_sha256": _file_sha256(engine_path),
            "matlab_source_sha256": _file_sha256(source_path),
            "simulation_config": asdict(config),
            "data_protocol_version": BATCH_DATA_PROTOCOL_VERSION,
            "measurement_version": MEASUREMENT_VERSION,
            "simulation_batch_mode": "shared_output_coupling",
            "relative_json": json_path.relative_to(root).as_posix(),
        }
        if json_path.exists():
            stored = json.loads(json_path.read_text(encoding="utf-8"))
            if _identity(stored) != _identity(base):
                raise ResumeMismatchError("existing batched run identity mismatch")
            if stored.get("status") == "completed":
                if stored.get("curves_available") is False and stored.get("relative_npz") is None:
                    records[row["configuration_id"]] = {**stored, "status": "verified_skip"}
                    continue
                if (stored.get("relative_npz") != raw_path.relative_to(root).as_posix()
                        or not raw_path.is_file()
                        or _file_sha256(raw_path) != stored.get("file_sha256")):
                    raise ResumeMismatchError("completed batched run payload mismatch")
                records[row["configuration_id"]] = {**stored, "status": "verified_skip"}
                continue
        pending.append((row, base, raw_path, json_path))

    if pending:
        parameters = torch.tensor([
            configurations[0]["edf_length_m"], configurations[0]["smf_length_m"],
            configurations[0]["pump_mW"]], dtype=torch.float64, device=device)
        try:
            results = simulate_dispersion_laser_oc_batch(
                parameters, output_fractions=[row[0]["output_fraction"] for row in pending],
                config=config, seed=seed, device=device)
        except (RuntimeError, FloatingPointError, ValueError) as exc:
            for row, base, _, json_path in pending:
                _atomic_json(json_path, {**base, "status": "execution_failed",
                    "error_type": type(exc).__name__, "error": str(exc),
                    "relative_npz": None})
            raise
        for (row, base, raw_path, json_path), result in zip(pending, results):
            completed = {
                **base, "status": "completed",
                "actual_round_trips": result["round_trips"],
                "convergence_round_trip": result.get("convergence_round_trip"),
                "statistical_steady_state_verified": bool(
                    result.get("statistical_steady_state_verified", False)),
                "stable_single_pulse": int(result.get("stable_single_pulse", 0)),
                "diagnostics": result.get("diagnostics", {}),
                "repetition_MHz": result.get("repetition_MHz"),
                "averaging_window": config.average_round_trips,
                "curves_available": result.get("curves_available", True),
                "relative_npz": None,
            }
            if completed["curves_available"]:
                ac_delay, autocorrelation = gaussian_intensity_autocorrelation(
                    result["time_ps"], result["time_power_W"])
                osa_wavelength, osa_linear, osa_db = osa_observation(
                    result["wavelength_nm"], result["spectrum_W_per_nm"])
                tensor_names = (
                    "time_ps", "time_power_W", "wavelength_nm", "spectrum_W_per_nm",
                    "spectrum_fft_raw", "final_field", "final_rng_state")
                payload = {name: result[name].detach().cpu().numpy()
                           for name in tensor_names}
                payload.update({
                    "ac_delay_ps": ac_delay.detach().cpu().numpy(),
                    "autocorrelation": autocorrelation.detach().cpu().numpy(),
                    "osa_wavelength_nm": osa_wavelength.detach().cpu().numpy(),
                    "osa_linear_relative": osa_linear.detach().cpu().numpy(),
                    "osa_relative_dB": osa_db.detach().cpu().numpy(),
                    "parameters": parameters.detach().cpu().numpy(),
                    "metadata_json": np.array(_canonical_json(base)),
                })
                _atomic_npz(raw_path, payload)
                completed["relative_npz"] = raw_path.relative_to(root).as_posix()
                completed["file_sha256"] = _file_sha256(raw_path)
            _atomic_json(json_path, completed)
            records[row["configuration_id"]] = completed
    return [records[row["configuration_id"]] for row in configurations]
