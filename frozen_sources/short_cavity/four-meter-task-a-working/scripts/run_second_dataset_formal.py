"""Run the first frozen CNT production batch after the pilot range gate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import torch

from laser_inv.data.second_dataset import configuration_identity, split_for_configuration
from scripts.run_second_dataset_provisional import (
    CONTINUOUS_KEYS, _canonical, _scale, _worker, build_worker_slots,
    parse_blockers)
from scripts.run_second_dataset_reference import _sha256, _write_json


def build_formal_pool(base_count, sobol_seed, seeds, bounds, oc_categories):
    if base_count <= 0 or not seeds or not oc_categories:
        raise ValueError("formal design inputs must be non-empty")
    unit = torch.quasirandom.SobolEngine(
        len(CONTINUOUS_KEYS), scramble=True, seed=sobol_seed).draw(base_count).double()
    cases = []
    position = 0
    for base_index, point in enumerate(unit.tolist()):
        settings = {key: _scale(value, bounds[key])
                    for key, value in zip(CONTINUOUS_KEYS, point)}
        for output_fraction in oc_categories:
            primary = {"edf_length_m": settings["edf_m"],
                       "smf_length_m": settings["smf_m"],
                       "pump_mW": settings["pump_mW"],
                       "output_fraction": output_fraction}
            configuration_id = configuration_identity(primary)
            split = split_for_configuration(configuration_id)
            for seed in seeds:
                payload = {"protocol": "second-dataset-formal-run-v1",
                           "seed": int(seed), "base_index": base_index,
                           "output_fraction": output_fraction, **settings}
                cases.append({"position": position,
                              "case_id": hashlib.sha256(_canonical(payload)).hexdigest(),
                              "configuration_id": configuration_id, "split": split,
                              "seed": int(seed), "stratum": "frozen_core",
                              "base_index": base_index,
                              "output_fraction": output_fraction, **settings})
                position += 1
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--range-gate", type=Path, required=True)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers-per-device", type=int, default=2)
    parser.add_argument("--base-count", type=int, default=96)
    parser.add_argument("--sobol-seed", type=int, default=20261018)
    parser.add_argument("--seeds", default="401,409")
    parser.add_argument("--blockers", default="")
    args = parser.parse_args(argv)
    gate = json.loads(args.range_gate.read_text(encoding="utf-8"))
    if gate.get("status") != "passed":
        raise RuntimeError("formal generation requires a passed pilot range gate")
    frozen = gate["frozen_ranges"]
    bounds = {key: tuple(value) for key, value in frozen["continuous"].items()}
    oc_categories = tuple(frozen["output_fraction_categories"])
    devices = tuple(int(value) for value in args.devices.split(","))
    seeds = tuple(int(value) for value in args.seeds.split(","))
    slots = build_worker_slots(devices, args.workers_per_device)
    blockers = parse_blockers(args.blockers)
    cases = build_formal_pool(args.base_count, args.sobol_seed, seeds,
                              bounds, oc_categories)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    for directory in ("cases", "logs", "worker_state"):
        (output / directory).mkdir()
    solver = Path(__file__).parents[1] / "laser_inv/simulator/cnt_laser_torch.py"
    split_counts = Counter(row["split"] for row in cases)
    manifest = {
        "protocol": "second-dataset-formal-batch-v1", "status": "formal",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "range_gate": str(args.range_gate.resolve()),
        "range_gate_sha256": _sha256(args.range_gate),
        "simulator_sha256": _sha256(solver), "runner_sha256": _sha256(Path(__file__)),
        "config_pool_sha256": hashlib.sha256(_canonical(cases)).hexdigest(),
        "sobol_seed": args.sobol_seed, "simulation_seeds": seeds,
        "base_count": args.base_count, "oc_categories": oc_categories,
        "bounds": bounds, "devices": devices,
        "workers_per_device": args.workers_per_device,
        "worker_slots": slots, "blockers_by_device": blockers,
        "run_count": len(cases),
        "configuration_count": args.base_count * len(oc_categories),
        "split_run_counts": dict(sorted(split_counts.items())), "cases": cases,
        "failure_fallback": "at most two workers per GPU; failed slots retry at one worker",
    }
    _write_json(output / "manifest.json", manifest)
    context = mp.get_context("spawn")
    processes = [context.Process(
        target=_worker,
        args=(index, len(slots), device, local_index,
              blockers.get(device, ()), cases, output,
              "formal", bounds),
        name=f"cnt-formal-gpu{device}-worker{local_index}")
        for index, (device, local_index) in enumerate(slots)]
    for process in processes:
        process.start()
    _write_json(output / "pids.json", {process.name: process.pid for process in processes})
    for process in processes:
        process.join()
    records = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((output / "cases").glob("*/record.json"))]
    completed = [row for row in records if row["status"] == "completed"]
    summary = {"status": "formal", "expected": len(cases), "records": len(records),
               "completed": len(completed), "failed": len(records) - len(completed),
               "positive": sum(row.get("label") == 1 for row in completed),
               "negative": sum(row.get("label") == 0 for row in completed),
               "round_trips_per_s": (sum(row["round_trips"] for row in completed) /
                                     sum(row["elapsed_s"] for row in completed)
                                     if completed else None)}
    _write_json(output / "summary.json", summary)
    files = {str(path.relative_to(output)): _sha256(path)
             for path in sorted(output.rglob("*")) if path.is_file()
             and path.name != "SHA256SUMS.json"}
    _write_json(output / "SHA256SUMS.json", {"files": files})
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if len(records) == len(cases) and not summary["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
