"""Select one frozen dispersion baseline from complete validation ledgers."""

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_inv.data.raw_store import _atomic_json
from laser_inv.evaluation.dispersion_freeze import validate_freeze_manifest
from scripts.evaluate_dispersion_candidates import _sha256, summarize_checkpoint_directory


METRICS = ("success_3", "success_1", "median_separated", "valid_rate",
           "ranked_valid_rate", "median_best_score", "step")


def select_single_baseline(rows: list[dict], generation_coverage_5pct: float) -> dict:
    threshold = generation_coverage_5pct - .05
    for row in rows:
        row["eligible"] = bool(
            row.get("complete") is True and row.get("finite") is True
            and all(key in row for key in METRICS)
            and all(math.isfinite(row[key]) for key in METRICS)
            and math.isfinite(row.get("coverage_5pct", float("nan")))
            and row.get("coverage_5pct", float("-inf")) >= threshold)
    eligible = [row for row in rows if row["eligible"]]
    if not eligible:
        raise ValueError("no eligible checkpoint")
    return max(eligible, key=lambda row: (
        row["success_3"], row["success_1"], row["median_separated"],
        row["valid_rate"], row["ranked_valid_rate"],
        -row["median_best_score"], -row["step"],
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, action="append", required=True)
    parser.add_argument("--generation-coverage-5pct", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    validate_freeze_manifest(manifest, args.dataset_dir)
    manifest["_manifest_sha256"] = _sha256(args.manifest)
    rows = []
    for directory in args.checkpoint_dir:
        rows.append({"name": directory.name, "path": str(directory),
                     **summarize_checkpoint_directory(directory, manifest)})
    winner = select_single_baseline(rows, args.generation_coverage_5pct)
    _atomic_json(args.output, {
        "generation_coverage_5pct": args.generation_coverage_5pct,
        "eligibility_floor": args.generation_coverage_5pct - .05,
        "rows": rows, "selected": winner,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
