"""Prepare and run deterministic long-cavity dataset shards."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_inv.data.dispersion_design import build_dispersion_design
from laser_inv.data.dispersion_store import (
    BATCH_DATA_PROTOCOL_VERSION, DATA_PROTOCOL_VERSION, MEASUREMENT_VERSION,
    generate_dispersion_oc_group, generate_dispersion_run,
)
from laser_inv.data.raw_store import _atomic_json, _canonical_json, _file_sha256
from laser_inv.simulator.dispersion_laser import DispersionLaserConfig


def select_runs(design, worker_index, worker_count):
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("invalid worker shard")
    owner = {row["configuration_id"]: index % worker_count
             for index, row in enumerate(design["configurations"])}
    return [row for row in design["runs"]
            if owner[row["configuration_id"]] == worker_index]


def select_run_groups(design, worker_index, worker_count):
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("invalid worker shard")
    groups = {}
    for row in design["runs"]:
        groups.setdefault((row["continuous_point_id"], row["seed"]), []).append(row)
    ordered = [sorted(group, key=lambda row: row["configuration_id"])
               for _, group in sorted(groups.items())]
    return [group for index, group in enumerate(ordered)
            if index % worker_count == worker_index]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--oc-batch", action="store_true")
    args = parser.parse_args(argv)
    if not args.source_commit.strip() or args.workers < 1 or not 0 <= args.worker_index < args.workers:
        parser.error("source commit and valid worker shard are required")

    design = build_dispersion_design()
    design["metadata"]["source_commit"] = args.source_commit
    design["metadata"]["simulation_config"] = asdict(DispersionLaserConfig())
    design["metadata"]["simulator_sha256"] = _file_sha256(ROOT / "laser_inv/simulator/dispersion_laser.py")
    design["metadata"]["matlab_source_sha256"] = _file_sha256(ROOT / "legacy/dispersion_laser_s/Laser_S.m")
    design["metadata"]["data_protocol_version"] = (
        BATCH_DATA_PROTOCOL_VERSION if args.oc_batch else DATA_PROTOCOL_VERSION)
    design["metadata"]["measurement_version"] = MEASUREMENT_VERSION
    if args.oc_batch:
        design["metadata"]["batch_engine_sha256"] = _file_sha256(
            ROOT / "laser_inv/simulator/laser_s_oc_batch.py")
    manifest = args.output_dir / "design.json"
    if manifest.exists():
        if _canonical_json(json.loads(manifest.read_text(encoding="utf-8"))) != _canonical_json(design):
            raise ValueError("frozen design or source commit differs from existing dataset")
    elif args.prepare_only:
        _atomic_json(manifest, design)
    else:
        raise FileNotFoundError("prepare frozen design before starting workers")
    if args.prepare_only:
        print(json.dumps({"configurations": len(design["configurations"]),
                          "runs": len(design["runs"]), "design": str(manifest)}))
        return 0

    configurations = {row["configuration_id"]: row for row in design["configurations"]}
    if args.oc_batch:
        for group in select_run_groups(design, args.worker_index, args.workers):
            results = generate_dispersion_oc_group(
                [configurations[run["configuration_id"]] for run in group],
                group[0]["seed"], args.output_dir, config=DispersionLaserConfig(),
                source_commit=args.source_commit, device=args.device)
            for run, result in zip(group, results):
                print(json.dumps({"run_id": run["run_id"], "status": result["status"],
                                  "stable_single_pulse": result.get("stable_single_pulse"),
                                  "actual_round_trips": result.get("actual_round_trips")}), flush=True)
    else:
        for run in select_runs(design, args.worker_index, args.workers):
            result = generate_dispersion_run(
                configurations[run["configuration_id"]], run["seed"], args.output_dir,
                config=DispersionLaserConfig(), source_commit=args.source_commit,
                device=args.device)
            print(json.dumps({"run_id": run["run_id"], "status": result["status"],
                              "stable_single_pulse": result.get("stable_single_pulse"),
                              "actual_round_trips": result.get("actual_round_trips")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
