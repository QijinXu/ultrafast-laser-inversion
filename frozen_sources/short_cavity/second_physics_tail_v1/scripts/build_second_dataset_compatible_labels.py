"""Freeze direct-compatible labels from completed positive CNT train records."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_inv.data.raw_store import _atomic_json
from laser_inv.data.second_dataset_compatibility import (
    build_direct_compatible_labels, validate_direct_compatible_labels,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    artifact = build_direct_compatible_labels(args.dataset_dir)
    if args.output.exists():
        stored = json.loads(args.output.read_text(encoding="utf-8"))
        validate_direct_compatible_labels(stored, args.dataset_dir)
        if stored != artifact:
            raise ValueError("existing compatible-label artifact differs")
    else:
        _atomic_json(args.output, artifact)
    validate_direct_compatible_labels(
        json.loads(args.output.read_text(encoding="utf-8")), args.dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
