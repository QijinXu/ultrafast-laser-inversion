"""Freeze a mode-preserving 50-label subset without changing source evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_inv.data.raw_store import _atomic_json
from laser_inv.data.second_dataset_compatibility import (
    cap_direct_compatible_labels, validate_direct_compatible_labels,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source_bytes = args.source.read_bytes()
    source = json.loads(source_bytes)
    validate_direct_compatible_labels(source, args.dataset_dir)
    capped = cap_direct_compatible_labels(source)
    capped["selection"]["source_artifact_sha256"] = hashlib.sha256(source_bytes).hexdigest()
    validate_direct_compatible_labels(capped, args.dataset_dir)
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf-8")) != capped:
            raise ValueError("existing capped artifact differs")
    else:
        _atomic_json(args.output, capped)
    print(json.dumps({"output": str(args.output),
                      "observations": len(capped["labels_by_observation"]),
                      "max_labels": max(map(len, capped["labels_by_observation"].values())),
                      "direct_edges": len(capped["edges"]),
                      "source_sha256": capped["selection"]["source_artifact_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
