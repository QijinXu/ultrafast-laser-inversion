"""Write the frozen 50-observation long-cavity test manifest."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_inv.data.raw_store import _atomic_json
from laser_inv.evaluation.dispersion_freeze import (
    build_test_manifest, validate_test_manifest,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = build_test_manifest(args.dataset_dir)
    validate_test_manifest(manifest, args.dataset_dir)
    if args.output.exists():
        if json.loads(args.output.read_text(encoding="utf-8")) != manifest:
            raise ValueError("existing frozen test manifest differs")
    else:
        _atomic_json(args.output, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
