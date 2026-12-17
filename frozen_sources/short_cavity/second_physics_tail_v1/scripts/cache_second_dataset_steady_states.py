"""Reproduce frozen train curves and cache their final complex CNT fields."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from laser_inv.data.second_dataset_inverse import SecondDatasetInverseDataset
from laser_inv.simulator.cnt_laser_torch import simulate_cnt_laser

SPEC = importlib.util.spec_from_file_location(
    "second_dataset_candidate_evaluator", ROOT / "scripts/evaluate_second_dataset_candidates.py")
EVALUATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)
_config, _physics = EVALUATOR._config, EVALUATOR._physics


CURVES = ("time_power_W", "acf_average", "spectrum_W_per_nm")


def verify_reference_curves(reference, reproduced):
    for name in CURVES:
        expected = np.asarray(reference[name])
        actual = np.asarray(reproduced[name])
        if expected.shape != actual.shape or not np.allclose(
                expected, actual, rtol=1e-5,
                atol=max(float(np.max(np.abs(expected))), 1e-30) * 1e-7):
            raise ValueError(f"frozen {name} does not match reproduced simulation")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    dataset = SecondDatasetInverseDataset(args.dataset_dir, "train")
    if not 0 <= args.start < args.stop <= len(dataset):
        parser.error("invalid train-index shard")
    manifest_sha = hashlib.sha256((args.dataset_dir / "manifest.json").read_bytes()).hexdigest()
    simulator_sha = hashlib.sha256(
        (ROOT / "laser_inv/simulator/cnt_laser_torch.py").read_bytes()).hexdigest()
    if dataset.manifest["simulator_sha256"] != simulator_sha:
        raise ValueError("simulator source differs from frozen dataset")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.start, args.stop):
        record, payload = dataset.rows[index]
        output = args.output_dir / f"{record['case_id']}.pt"
        identity = {
            "case_id": record["case_id"], "index": index,
            "record_payload_sha256": record["record_payload_sha256"],
            "curves_sha256": record["curves_sha256"],
            "manifest_sha256": manifest_sha, "simulator_sha256": simulator_sha,
        }
        if output.exists():
            saved = torch.load(output, map_location="cpu", weights_only=False)
            if saved["identity"] != identity:
                raise ValueError(f"existing cache identity mismatch: {output}")
            continue
        parameters = torch.tensor(
            [record["edf_m"], record["smf_m"], record["pump_mW"]],
            dtype=torch.float64, device=args.device)
        with torch.no_grad():
            result = simulate_cnt_laser(
                parameters, output_fraction=record["output_fraction"],
                config=_config(record, record["seed"]),
                physics=_physics(record), mode="adaptive")
        if result["round_trips"] != record["round_trips"]:
            raise ValueError(f"frozen round-trip count mismatch: {record['case_id']}")
        with np.load(payload, allow_pickle=False) as arrays:
            verify_reference_curves(
                arrays, {name: result[name].detach().cpu().numpy() for name in CURVES})
        value = {"identity": identity,
                 "final_field": result["final_field"].detach().cpu(),
                 "round_trips": result["round_trips"]}
        with tempfile.NamedTemporaryFile(dir=args.output_dir, suffix=".pt",
                                         delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(value, temporary)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        print(json.dumps({"index": index, "case_id": record["case_id"],
                          "round_trips": result["round_trips"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
