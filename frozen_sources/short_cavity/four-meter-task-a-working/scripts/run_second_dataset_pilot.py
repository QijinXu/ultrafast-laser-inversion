"""Run a one-factor-at-a-time multi-seed CNT parameter pilot on multiple GPUs."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from laser_inv.simulator.cnt_laser_torch import (
    CNTLaserConfig, CNTLaserPhysics, simulate_cnt_laser)
from scripts.run_second_dataset_reference import _sha256, _width, _write_json


REFERENCE = {
    "edf_m": .4093001747937448, "smf_m": 4.861246799644238,
    "output_fraction": .1, "pump_mW": 100.,
    "pc_retardance_rad": 1.554231132070377,
    "pdl_db": .07909022430415936,
    "sa_depth": .1460393524210648,
    "sa_saturation_power_W": 55.546357842413144,
    "sa_recovery_ps": .2541215319442568,
}
RANGES = {
    "edf_m": (.40, .45), "smf_m": (4.7, 4.9),
    "output_fraction": (.08, .12), "pump_mW": (90., 110.),
    "pc_retardance_rad": (1.30, 1.80), "pdl_db": (0., .15),
    "sa_depth": (.12, .18), "sa_saturation_power_W": (45., 65.),
    "sa_recovery_ps": (.20, .35),
}


def build_cases(seeds):
    cases = []
    for seed in seeds:
        designs = [("reference", "reference", REFERENCE)]
        for factor, bounds in RANGES.items():
            for level, value in zip(("low", "high"), bounds):
                settings = dict(REFERENCE)
                settings[factor] = value
                designs.append((factor, level, settings))
        for factor, level, settings in designs:
            identity = hashlib.sha256(json.dumps(
                {"seed": seed, **settings}, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest()[:16]
            cases.append({"case_id": identity, "factor": factor,
                          "level": level, "seed": int(seed), **settings})
    return cases


def assigned_positions(worker_index, worker_count, case_count):
    return list(range(worker_index, case_count, worker_count))


def _worker(worker_index, worker_count, device_index, cases, output_dir):
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    log_path = output_dir / "logs" / f"worker_gpu{device_index}.jsonl"
    for position in assigned_positions(worker_index, worker_count, len(cases)):
        case = cases[position]
        target = output_dir / "cases" / case["case_id"]
        target.mkdir(parents=True, exist_ok=False)
        config = CNTLaserConfig(seed=case["seed"])
        physics = replace(CNTLaserPhysics(),
            pc_retardance_rad=case["pc_retardance_rad"], pdl_db=case["pdl_db"],
            sa_depth=case["sa_depth"],
            sa_saturation_power_W=case["sa_saturation_power_W"],
            sa_recovery_ps=case["sa_recovery_ps"])
        parameters = torch.tensor([case["edf_m"], case["smf_m"], case["pump_mW"]],
                                  dtype=torch.float64, device=device)
        started = time.perf_counter()
        try:
            with torch.no_grad():
                result = simulate_cnt_laser(
                    parameters, output_fraction=case["output_fraction"],
                    config=config, physics=physics, mode="adaptive")
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            arrays = {key: value.detach().cpu().numpy() for key, value in result.items()
                      if isinstance(value, torch.Tensor) and key in {
                          "time_ps", "time_power_W", "acf_average", "wavelength_nm",
                          "spectrum_W_per_nm", "output_energy_pJ"}}
            np.savez_compressed(target / "curves.npz", **arrays)
            record = {
                **case, "status": "completed", "gpu": device_index,
                "elapsed_s": elapsed, "round_trips": result["round_trips"],
                "round_trips_per_s": result["round_trips"] / elapsed,
                "converged": bool(result["converged"]),
                "label": result["diagnostics"]["label"],
                "failure_reasons": result["diagnostics"]["failure_reasons"],
                "mean_output_mW": float(result["mean_output_mW"]),
                "pulse_fwhm_ps": result["pulse_fwhm_ps"],
                "spectrum_fwhm_nm": _width(arrays["wavelength_nm"],
                                             arrays["spectrum_W_per_nm"]),
                "acf_fwhm_ps": _width(arrays["time_ps"], arrays["acf_average"]),
                "time_edge_fraction": float(result["time_edge_fraction"]),
                "spectral_edge_fraction": float(result["spectral_edge_fraction"]),
                "pulse_peaks": result["pulse_peaks"],
                "simulation": asdict(config), "physics": asdict(physics),
            }
        except Exception as error:
            record = {**case, "status": "failed", "gpu": device_index,
                      "elapsed_s": time.perf_counter() - started,
                      "error": f"{type(error).__name__}: {error}"}
        _write_json(target / "record.json", record)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", default="2,3,4,5,6,7")
    parser.add_argument("--seeds", default="7,17")
    args = parser.parse_args(argv)
    devices = tuple(int(value) for value in args.devices.split(","))
    seeds = tuple(int(value) for value in args.seeds.split(","))
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("devices must be unique")
    cases = build_cases(seeds)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    (output / "logs").mkdir()
    manifest = {
        "protocol": "second-dataset-cnt-oat-pilot-v1",
        "devices": devices, "seeds": seeds, "ranges": RANGES,
        "reference": REFERENCE, "case_count": len(cases), "cases": cases,
        "solver_sha256": _sha256(Path(__file__).parents[1]
                                  / "laser_inv/simulator/cnt_laser_torch.py"),
        "runner_sha256": _sha256(Path(__file__)),
    }
    _write_json(output / "manifest.json", manifest)
    context = mp.get_context("spawn")
    processes = [context.Process(target=_worker,
                   args=(index, len(devices), device, cases, output),
                   name=f"cnt-pilot-gpu{device}")
                 for index, device in enumerate(devices)]
    for process in processes:
        process.start()
    _write_json(output / "pids.json",
                {process.name: process.pid for process in processes})
    for process in processes:
        process.join()
    records = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((output / "cases").glob("*/record.json"))]
    completed = [record for record in records if record["status"] == "completed"]
    positive = [record for record in completed if record["label"] == 1]
    throughput = {}
    for device in devices:
        rows = [record for record in completed if record["gpu"] == device]
        throughput[str(device)] = (sum(row["round_trips"] for row in rows)
                                   / sum(row["elapsed_s"] for row in rows)) if rows else None
    recommendations = {key: ([min(row[key] for row in positive),
                              max(row[key] for row in positive)] if positive else None)
                       for key in RANGES}
    summary = {"case_count": len(cases), "completed": len(completed),
               "failed": len(records) - len(completed), "positive": len(positive),
               "negative": len(completed) - len(positive),
               "convergence_rate": (sum(row["converged"] for row in completed)
                                    / len(completed) if completed else None),
               "round_trips_per_s_by_gpu": throughput,
               "positive_envelope_recommendation": recommendations}
    _write_json(output / "summary.json", summary)
    files = {str(path.relative_to(output)): _sha256(path)
             for path in sorted(output.rglob("*")) if path.is_file()
             and path.name != "SHA256SUMS.json"}
    _write_json(output / "SHA256SUMS.json", {"files": files})
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if len(records) == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
