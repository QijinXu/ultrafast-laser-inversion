"""Run and archive the frozen 1017 CNT reference condition."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from laser_inv.simulator.cnt_laser_torch import (
    CNTLaserConfig, CNTLaserPhysics, simulate_cnt_laser)


def _width(axis, curve):
    axis, curve = np.asarray(axis), np.asarray(curve)
    peak = int(np.argmax(curve))
    half = curve[peak] / 2
    left = np.flatnonzero(curve[:peak] < half)
    right = np.flatnonzero(curve[peak + 1:] < half)
    if not len(left) or not len(right):
        return None
    li, ri = int(left[-1]), peak + 1 + int(right[0])
    lx = np.interp(half, curve[li:li + 2], axis[li:li + 2])
    rx = np.interp(half, curve[ri - 1:ri + 1][::-1],
                   axis[ri - 1:ri + 1][::-1])
    return float(rx - lx)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-json", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--round-trips", type=int, default=4000)
    parser.add_argument("--min-round-trips", type=int, default=1200)
    parser.add_argument("--average-round-trips", type=int, default=400)
    parser.add_argument("--check-every", type=int, default=100)
    parser.add_argument("--stable-checks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-ase", action="store_true")
    args = parser.parse_args(argv)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    config = CNTLaserConfig(
        samples=args.samples, round_trips=args.round_trips,
        min_round_trips=args.min_round_trips, check_every=args.check_every,
        stable_checks=args.stable_checks,
        average_round_trips=args.average_round_trips, seed=args.seed,
        ase_enabled=not args.no_ase)
    physics = CNTLaserPhysics()
    parameters = torch.tensor([physics.edf_reference_m, 4.861246799644238,
                               physics.pump_reference_mW],
                              dtype=torch.float64, device=device)
    provenance = {
        "protocol": "second-dataset-cnt-reference-run-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "torch": torch.__version__,
        "device": str(device),
        "cuda_device": (torch.cuda.get_device_name(device)
                        if device.type == "cuda" else None),
        "simulation": asdict(config), "physics": asdict(physics),
        "parameters": {"edf_m": float(parameters[0]),
                       "smf_m": float(parameters[1]),
                       "pump_mW": float(parameters[2]),
                       "output_fraction": .1},
        "solver_sha256": _sha256(Path(__file__).parents[1]
                                  / "laser_inv/simulator/cnt_laser_torch.py"),
        "runner_sha256": _sha256(Path(__file__)),
    }
    if args.reference_json:
        provenance["reference_json"] = str(args.reference_json.resolve())
        provenance["reference_json_sha256"] = _sha256(args.reference_json)
    _write_json(output / "config.json", provenance)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        result = simulate_cnt_laser(parameters, output_fraction=.1,
                                    config=config, physics=physics,
                                    mode="adaptive")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    arrays = {key: value.detach().cpu().numpy() for key, value in result.items()
              if isinstance(value, torch.Tensor) and key != "final_field"}
    np.savez_compressed(output / "curves.npz", **arrays)
    spectrum_fwhm = _width(arrays["wavelength_nm"], arrays["spectrum_W_per_nm"])
    acf_fwhm = _width(arrays["time_ps"], arrays["acf_average"])
    tail = arrays["output_energy_pJ"][-min(args.average_round_trips,
                                            result["round_trips"]):]
    metrics = {
        "elapsed_s": elapsed, "round_trips": result["round_trips"],
        "round_trips_per_s": result["round_trips"] / elapsed,
        "converged": bool(result["converged"]),
        "output_energy_tail_mean_pJ": float(tail.mean()),
        "output_energy_tail_cv": float(tail.std(ddof=1) / tail.mean()),
        "mean_output_mW": float(result["mean_output_mW"]),
        "mean_gain_supply_mW": float(result["mean_gain_supply_mW"]),
        "pulse_fwhm_ps": result["pulse_fwhm_ps"],
        "spectrum_fwhm_nm": spectrum_fwhm,
        "acf_fwhm_ps": acf_fwhm,
        "pulse_peaks": result["pulse_peaks"],
        "time_edge_fraction": float(result["time_edge_fraction"]),
        "spectral_edge_fraction": float(result["spectral_edge_fraction"]),
        "repetition_Hz": float(result["repetition_Hz"]),
        "net_beta2_ps2": float(result["net_beta2_ps2"]),
        "diagnostics": result["diagnostics"],
        "peak_cuda_memory_bytes": (torch.cuda.max_memory_allocated(device)
                                   if device.type == "cuda" else 0),
    }
    if args.reference_json:
        reference = json.loads(args.reference_json.read_text(encoding="utf-8"))["simulation"]
        metrics["matlab_reference"] = reference
        metrics["matlab_differences"] = {
            "round_trips": metrics["round_trips"] - reference["actual_round_trips"],
            "mean_output_mW": metrics["mean_output_mW"] - reference["mean_output_mW"],
            "pulse_fwhm_ps": metrics["pulse_fwhm_ps"] - reference["pulse_fwhm_ps"],
            "time_edge_fraction": (metrics["time_edge_fraction"]
                                   - reference["time_edge_fraction"]),
            "spectral_edge_fraction": (metrics["spectral_edge_fraction"]
                                       - reference["spectral_edge_fraction"]),
        }
    _write_json(output / "metrics.json", metrics)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    axes[0, 0].plot(np.arange(1, len(arrays["output_energy_pJ"]) + 1),
                    arrays["output_energy_pJ"])
    axes[0, 0].set(xlabel="Round trip", ylabel="Output energy (pJ)")
    axes[0, 1].plot(arrays["time_ps"], arrays["time_power_W"])
    axes[0, 1].set(xlabel="Time (ps)", ylabel="Power (W)", xlim=(-2, 2))
    spectrum = arrays["spectrum_W_per_nm"]
    axes[1, 0].plot(arrays["wavelength_nm"], spectrum / spectrum.max())
    axes[1, 0].set(xlabel="Wavelength (nm)", ylabel="Normalized spectrum",
                   xlim=(1543, 1573))
    acf = arrays["acf_average"]
    axes[1, 1].plot(arrays["time_ps"], acf / acf.max())
    axes[1, 1].set(xlabel="Delay (ps)", ylabel="Normalized ACF", xlim=(-2, 2))
    fig.savefig(output / "curves.png", dpi=180)
    plt.close(fig)
    files = {path.name: _sha256(path) for path in sorted(output.iterdir())
             if path.is_file() and path.name != "SHA256SUMS.json"}
    _write_json(output / "SHA256SUMS.json", {"files": files})
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
