"""Build an atomic direct-compatible label artifact for dispersion training."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_inv.data.dispersion_compatibility import (
    build_direct_compatible_labels,
    validate_direct_compatible_labels,
)


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp",
                                     encoding="utf-8", delete=False) as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=.05)
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args(argv)
    artifact = build_direct_compatible_labels(
        args.dataset_dir, threshold=args.threshold, chunk_size=args.chunk_size)
    if args.output.exists():
        stored = json.loads(args.output.read_text(encoding="utf-8"))
        validate_direct_compatible_labels(stored, args.dataset_dir)
        if stored != artifact:
            raise ValueError("existing compatible-label artifact differs")
    else:
        _atomic_json(args.output, artifact)
    stored = json.loads(args.output.read_text(encoding="utf-8"))
    validate_direct_compatible_labels(stored, args.dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
