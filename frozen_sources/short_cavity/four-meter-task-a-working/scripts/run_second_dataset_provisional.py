"""Generate a gated provisional CNT dataset with deterministic Sobol coverage."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from laser_inv.data.second_dataset import configuration_identity, split_for_configuration
from laser_inv.simulator.cnt_laser_torch import (
    CNTLaserConfig, CNTLaserPhysics, simulate_cnt_laser)
from scripts.run_second_dataset_pilot import REFERENCE
from scripts.run_second_dataset_reference import _sha256, _width, _write_json


CORE_BOUNDS = {
    "edf_m": (.38, .47), "smf_m": (4.60, 5.00), "pump_mW": (85., 115.),
    "pc_retardance_rad": (1.25, 1.85), "pdl_db": (0., .18),
    "sa_depth": (.115, .185), "sa_saturation_power_W": (42., 68.),
    "sa_recovery_ps": (.18, .38),
}
BOUNDARY_BOUNDS = {
    "edf_m": (.32, .53), "smf_m": (4.30, 5.30), "pump_mW": (70., 130.),
    "pc_retardance_rad": (.95, 2.15), "pdl_db": (0., .30),
    "sa_depth": (.08, .22), "sa_saturation_power_W": (30., 85.),
    "sa_recovery_ps": (.10, .55),
}
CORE_OC = (.06, .08, .10, .12, .14)
BOUNDARY_OC = (.04, .16, .20)
CONTINUOUS_KEYS = tuple(CORE_BOUNDS)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode()


def parse_blockers(value):
    if not value:
        return {}
    result = {}
    for group in value.split(";"):
        device, raw_pids = group.split(":", 1)
        result[int(device)] = tuple(int(pid) for pid in raw_pids.split(",") if pid)
    return result


def build_worker_slots(devices, workers_per_device):
    if workers_per_device not in (1, 2):
        raise ValueError("workers per device must be one or two")
    return [(device, local_index) for device in devices
            for local_index in range(workers_per_device)]


def _scale(unit, bounds):
    return bounds[0] + float(unit) * (bounds[1] - bounds[0])


def build_pool(size, sobol_seed, seeds):
    if size <= 0 or not seeds:
        raise ValueError("size and seeds must be non-empty")
    core_count = 3 * size // 4
    unit = torch.quasirandom.SobolEngine(
        len(CONTINUOUS_KEYS), scramble=True, seed=sobol_seed).draw(size).double()
    cases = []
    for index, point in enumerate(unit.tolist()):
        stratum = "core" if index < core_count else "boundary"
        bounds = CORE_BOUNDS if stratum == "core" else BOUNDARY_BOUNDS
        oc_values = CORE_OC if stratum == "core" else BOUNDARY_OC
        settings = {key: _scale(value, bounds[key])
                    for key, value in zip(CONTINUOUS_KEYS, point)}
        settings["output_fraction"] = oc_values[index % len(oc_values)]
        seed = int(seeds[index % len(seeds)])
        primary = {
            "edf_length_m": settings["edf_m"],
            "smf_length_m": settings["smf_m"],
            "pump_mW": settings["pump_mW"],
            "output_fraction": settings["output_fraction"],
        }
        configuration_id = configuration_identity(primary)
        payload = {"protocol": "second-dataset-provisional-config-v1",
                   "seed": seed, "stratum": stratum, **settings}
        case_id = hashlib.sha256(_canonical(payload)).hexdigest()
        cases.append({"position": index, "case_id": case_id,
                      "configuration_id": configuration_id,
                      "split": split_for_configuration(configuration_id),
                      "seed": seed, "stratum": stratum, **settings})
    return cases


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for_blockers(device, worker_local_index, blockers, output):
    state = output / "worker_state" / f"gpu{device}_worker{worker_local_index}.json"
    while any(_pid_alive(pid) for pid in blockers):
        _write_json(state, {"device": device, "status": "waiting_for_blockers",
                            "blockers": [pid for pid in blockers if _pid_alive(pid)],
                            "updated_utc": datetime.now(timezone.utc).isoformat()})
        time.sleep(10)
    _write_json(state, {"device": device, "status": "running", "blockers": [],
                        "updated_utc": datetime.now(timezone.utc).isoformat()})


def _worker(worker_index, worker_count, device_index, worker_local_index,
            blockers, cases, output, lifecycle="provisional", normalization_bounds=None):
    _wait_for_blockers(device_index, worker_local_index, blockers, output)
    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)
    log_path = output / "logs" / f"worker_gpu{device_index}_{worker_local_index}.jsonl"
    for position in range(worker_index, len(cases), worker_count):
        case = cases[position]
        target = output / "cases" / case["case_id"]
        target.mkdir(parents=True, exist_ok=False)
        config = CNTLaserConfig(seed=case["seed"])
        physics = replace(
            CNTLaserPhysics(), pc_retardance_rad=case["pc_retardance_rad"],
            pdl_db=case["pdl_db"], sa_depth=case["sa_depth"],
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
            if any(not np.isfinite(value).all() for value in arrays.values()):
                raise FloatingPointError("nonfinite observation array")
            curve_path = target / "curves.npz"
            np.savez_compressed(curve_path, **arrays)
            tail = arrays["output_energy_pJ"][-min(
                config.average_round_trips, result["round_trips"]):]
            observables = {
                "output_energy_tail_mean_pJ": float(tail.mean()),
                "output_energy_tail_cv": float(tail.std(ddof=1) / tail.mean()),
                "mean_output_mW": float(result["mean_output_mW"]),
                "pulse_fwhm_ps": result["pulse_fwhm_ps"],
                "spectrum_fwhm_nm": _width(arrays["wavelength_nm"],
                                             arrays["spectrum_W_per_nm"]),
                "acf_fwhm_ps": _width(arrays["time_ps"], arrays["acf_average"]),
            }
            normalization_bounds = normalization_bounds or CORE_BOUNDS
            normalized = {key: 2 * (case[key] - normalization_bounds[key][0]) /
                          (normalization_bounds[key][1] - normalization_bounds[key][0]) - 1
                          for key in CONTINUOUS_KEYS}
            record = {
                **case, "status": "completed", "lifecycle": lifecycle,
                "gpu": device_index, "elapsed_s": elapsed,
                "round_trips": result["round_trips"],
                "round_trips_per_s": result["round_trips"] / elapsed,
                "converged": bool(result["converged"]),
                "label": result["diagnostics"]["label"],
                "failure_reasons": result["diagnostics"]["failure_reasons"],
                "observables": observables,
                "time_edge_fraction": float(result["time_edge_fraction"]),
                "spectral_edge_fraction": float(result["spectral_edge_fraction"]),
                "pulse_peaks": result["pulse_peaks"],
                "parameter_normalization_draft": normalized,
                "simulation": asdict(config), "physics": asdict(physics),
                "curves_sha256": _sha256(curve_path),
            }
            record["record_payload_sha256"] = hashlib.sha256(
                _canonical(record)).hexdigest()
        except Exception as error:
            record = {**case, "status": "failed", "lifecycle": lifecycle,
                      "gpu": device_index,
                      "elapsed_s": time.perf_counter() - started,
                      "error": f"{type(error).__name__}: {error}"}
        _write_json(target / "record.json", record)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
    _write_json(output / "worker_state" /
                f"gpu{device_index}_worker{worker_local_index}.json",
                {"device": device_index, "status": "completed",
                 "updated_utc": datetime.now(timezone.utc).isoformat()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers-per-device", type=int, default=1)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--sobol-seed", type=int, default=20261017)
    parser.add_argument("--seeds", default="101,211,307")
    parser.add_argument("--blockers", default="")
    parser.add_argument("--reference-gate", type=Path, required=True)
    parser.add_argument("--reference-gate-version", default="cnt-reference-gate-v1")
    args = parser.parse_args(argv)
    devices = tuple(int(value) for value in args.devices.split(","))
    seeds = tuple(int(value) for value in args.seeds.split(","))
    blockers = parse_blockers(args.blockers)
    if not devices or len(devices) != len(set(devices)):
        raise ValueError("devices must be unique")
    worker_slots = build_worker_slots(devices, args.workers_per_device)
    cases = build_pool(args.size, args.sobol_seed, seeds)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    for directory in ("cases", "logs", "worker_state"):
        (output / directory).mkdir()
    solver = Path(__file__).parents[1] / "laser_inv/simulator/cnt_laser_torch.py"
    manifest = {
        "protocol": "second-dataset-gated-provisional-v1",
        "status": "provisional",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reference_gate": {"version": args.reference_gate_version,
                           "status": "passed",
                           "artifact": str(args.reference_gate.resolve()),
                           "artifact_sha256": _sha256(args.reference_gate)},
        "pilot_range_gate": {"version": "cnt-pilot-range-gate-v1",
                             "status": "pending"},
        "simulator_sha256": _sha256(solver), "runner_sha256": _sha256(Path(__file__)),
        "config_pool_sha256": hashlib.sha256(_canonical(cases)).hexdigest(),
        "sobol_seed": args.sobol_seed, "simulation_seeds": seeds,
        "devices": devices, "workers_per_device": args.workers_per_device,
        "worker_slots": worker_slots, "blockers_by_device": blockers,
        "size": len(cases), "core_bounds": CORE_BOUNDS,
        "boundary_bounds": BOUNDARY_BOUNDS, "core_oc_classes": CORE_OC,
        "boundary_oc_classes": BOUNDARY_OC, "cases": cases,
        "promotion_policy": "reference_gate_and_pilot_range_gate_must_pass",
        "reuse_policy": "promote_raw_simulation_without_recomputation",
    }
    _write_json(output / "manifest.json", manifest)
    context = mp.get_context("spawn")
    processes = [context.Process(
        target=_worker,
        args=(index, len(worker_slots), device, local_index,
              blockers.get(device, ()), cases, output),
        name=f"cnt-provisional-gpu{device}-worker{local_index}")
        for index, (device, local_index) in enumerate(worker_slots)]
    for process in processes:
        process.start()
    _write_json(output / "pids.json",
                {process.name: process.pid for process in processes})
    for process in processes:
        process.join()
    records = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((output / "cases").glob("*/record.json"))]
    completed = [row for row in records if row["status"] == "completed"]
    summary = {
        "status": "provisional", "expected": len(cases), "records": len(records),
        "completed": len(completed), "failed": len(records) - len(completed),
        "positive": sum(row.get("label") == 1 for row in completed),
        "negative": sum(row.get("label") == 0 for row in completed),
        "round_trips_per_s": (sum(row["round_trips"] for row in completed) /
                              sum(row["elapsed_s"] for row in completed)
                              if completed else None),
    }
    _write_json(output / "summary.json", summary)
    files = {str(path.relative_to(output)): _sha256(path)
             for path in sorted(output.rglob("*")) if path.is_file()
             and path.name != "SHA256SUMS.json"}
    _write_json(output / "SHA256SUMS.json", {"files": files})
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if len(records) == len(cases) and not summary["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
