"""Validate the CNT OAT pilot and freeze the first production range gate."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from scripts.run_second_dataset_pilot import RANGES
from scripts.run_second_dataset_reference import _sha256, _write_json


def assess_gate(records, factors, seeds):
    lookup = {(row["factor"], row["level"], row["seed"]): row for row in records}
    failures = []
    for factor in factors:
        for level in ("low", "high"):
            for seed in seeds:
                row = lookup.get((factor, level, seed))
                if (row is None or row.get("status") != "completed"
                        or not row.get("converged") or row.get("label") != 1):
                    failures.append(f"{factor}:{level}:seed{seed}")
    return {"passed": not failures, "failures": failures}


def _verify_sha(root):
    artifact = json.loads((root / "SHA256SUMS.json").read_text(encoding="utf-8"))
    mismatches = []
    for relative, expected in artifact["files"].items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            mismatches.append(relative)
    return {"checked": len(artifact["files"]), "mismatches": mismatches,
            "manifest_sha256": _sha256(root / "SHA256SUMS.json")}


def _group_stats(records):
    metrics = ("elapsed_s", "round_trips", "round_trips_per_s", "mean_output_mW",
               "pulse_fwhm_ps", "spectrum_fwhm_nm", "acf_fwhm_ps",
               "time_edge_fraction", "spectral_edge_fraction", "pulse_peaks")
    groups = defaultdict(list)
    for row in records:
        groups[(row["factor"], row["level"])].append(row)
    result = {}
    for (factor, level), rows in sorted(groups.items()):
        values = {}
        for metric in metrics:
            finite = [float(row[metric]) for row in rows
                      if row.get(metric) is not None and np.isfinite(row[metric])]
            values[metric] = ({"mean": float(np.mean(finite)),
                               "min": min(finite), "max": max(finite)}
                              if finite else None)
        result[f"{factor}:{level}"] = {
            "count": len(rows),
            "positive": sum(row.get("label") == 1 for row in rows),
            "converged": sum(bool(row.get("converged")) for row in rows),
            "metrics": values,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.pilot_dir.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    records = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((root / "cases").glob("*/record.json"))]
    if len(records) != manifest["case_count"]:
        raise RuntimeError(f"pilot incomplete: {len(records)}/{manifest['case_count']}")
    integrity = _verify_sha(root)
    if integrity["mismatches"]:
        raise RuntimeError(f"pilot SHA mismatch: {integrity['mismatches']}")
    seeds = tuple(manifest["seeds"])
    gate = assess_gate(records, tuple(RANGES), seeds)
    completed = [row for row in records if row.get("status") == "completed"]
    failure_types = Counter(reason for row in completed
                            for reason in row.get("failure_reasons", []))
    frozen = {
        "continuous": {key: list(value) for key, value in RANGES.items()
                       if key != "output_fraction"},
        "output_fraction_categories": [RANGES["output_fraction"][0], .10,
                                       RANGES["output_fraction"][1]],
        "negative_sampling": {
            "policy": "separate_boundary_stratum_only",
            "target_fraction": .15,
            "note": "Do not dilute the stable-positive core with OAT-untested wide bounds.",
        },
    }
    result = {
        "protocol": "second-dataset-pilot-range-gate-v1",
        "status": "passed" if gate["passed"] else "failed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pilot_dir": str(root), "pilot_manifest_sha256": _sha256(root / "manifest.json"),
        "pilot_sha_manifest": integrity,
        "expected": manifest["case_count"], "records": len(records),
        "completed": len(completed), "execution_failed": len(records) - len(completed),
        "positive": sum(row.get("label") == 1 for row in completed),
        "negative": sum(row.get("label") == 0 for row in completed),
        "convergence_rate": (sum(bool(row.get("converged")) for row in completed)
                             / len(completed)),
        "failure_types": dict(sorted(failure_types.items())),
        "endpoint_gate": gate, "frozen_ranges": frozen,
        "factor_response": _group_stats(completed),
    }
    _write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if gate["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
