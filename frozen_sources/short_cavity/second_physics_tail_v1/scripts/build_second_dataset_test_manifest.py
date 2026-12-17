"""Freeze 50 OC-stratified stable-positive test records without decoding curves."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
OC_CATEGORIES = (.08, .10, .12)


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _order_key(identity, seed):
    return hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()


def build_test_manifest(dataset_dir, *, source_commit=None, seed=20261019):
    root = Path(dataset_dir)
    source_path = root / "manifest.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if (source.get("protocol") != "second-dataset-formal-batch-v1"
            or source.get("oc_categories") != list(OC_CATEGORIES)):
        raise ValueError("unexpected second-dataset protocol or OC categories")
    cases = source["cases"]
    for key in ("case_id", "configuration_id"):
        identities = [row[key] for row in cases]
        if any(not isinstance(value, str) or not value for value in identities):
            raise ValueError(f"invalid {key}")
        if key == "case_id" and len(set(identities)) != len(identities):
            raise ValueError(f"duplicate {key} in source manifest")
    configurations = {}
    for expected in cases:
        identity = tuple(expected[key] for key in (
            "split", "edf_m", "smf_m", "pump_mW", "output_fraction"))
        previous = configurations.setdefault(expected["configuration_id"], identity)
        if previous != identity:
            raise ValueError(f"configuration conflict for {expected['configuration_id']}")
    grouped = {oc: [] for oc in OC_CATEGORIES}
    for expected in cases:
        case_id = expected["case_id"]
        if (case_id in {".", ".."} or "/" in case_id or "\\" in case_id
                or ":" in case_id):
            raise ValueError("invalid case_id path")
        if expected["split"] not in {"train", "validation", "test"}:
            raise ValueError("invalid source split")
        if expected["split"] != "test":
            continue
        case_dir = root / "cases" / case_id
        record_path = case_dir / "record.json"
        if not record_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("status") != "completed" or record.get("label") != 1:
            continue
        for key in ("case_id", "configuration_id", "split", "edf_m", "smf_m",
                    "pump_mW", "output_fraction"):
            if key not in expected or record.get(key) != expected[key]:
                raise ValueError(f"record/manifest mismatch for {case_id}: {key}")
        oc = record["output_fraction"]
        if oc not in grouped:
            raise ValueError(f"unexpected OC fraction for {case_id}")
        payload = case_dir / "curves.npz"
        if not payload.is_file() or _file_sha256(payload) != record.get("curves_sha256"):
            raise ValueError(f"positive payload hash mismatch for {case_id}")
        grouped[oc].append({
            "case_id": case_id, "configuration_id": record["configuration_id"],
            "split": "test", "output_fraction": oc,
            "payload_sha256": record["curves_sha256"],
            "record_sha256": _file_sha256(record_path),
        })
    eligible_oc_counts = {str(oc): len(rows) for oc, rows in grouped.items()}
    for oc, rows in grouped.items():
        representatives = {}
        for row in sorted(rows, key=lambda row: _order_key(row["case_id"], seed)):
            representatives.setdefault(row["configuration_id"], row)
        grouped[oc] = list(representatives.values())
    base, remainder = divmod(50, len(OC_CATEGORIES))
    extra = set(sorted(grouped, key=lambda oc: _order_key(f"oc-{oc}", seed))[:remainder])
    counts = {oc: base + int(oc in extra) for oc in grouped}
    if any(len(grouped[oc]) < counts[oc] for oc in grouped):
        raise ValueError("insufficient stable-positive test configurations per OC class")
    selected = [row for oc in OC_CATEGORIES for row in sorted(
        grouped[oc], key=lambda row: _order_key(row["configuration_id"], seed))[:counts[oc]]]
    if source_commit is None:
        source_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True).stdout.strip()
    if (not isinstance(source_commit, str) or len(source_commit) != 40
            or any(char not in "0123456789abcdef" for char in source_commit)):
        raise ValueError("source_commit must be a full lowercase Git commit SHA")
    return {
        "protocol": "second-dataset-test-v1", "selection_seed": seed,
        "source_commit": source_commit,
        "source_manifest_sha256": _file_sha256(source_path),
        "eligible_pool_count": sum(eligible_oc_counts.values()),
        "eligible_oc_counts": eligible_oc_counts,
        "eligible_configuration_count": sum(map(len, grouped.values())),
        "eligible_configuration_oc_counts": {str(oc): len(grouped[oc]) for oc in grouped},
        "oc_counts": {str(oc): counts[oc] for oc in counts},
        "num_samples": 50, "seeds": [20261001, 20261002, 20261003],
        "error_threshold": .05,
        "rows": [{"position": position, **row} for position, row in enumerate(selected)],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit")
    args = parser.parse_args(argv)
    manifest = build_test_manifest(args.dataset_dir, source_commit=args.source_commit)
    payload = (json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                          allow_nan=False) + "\n").encode("utf-8")
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise ValueError("existing frozen test manifest differs")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("wb", dir=args.output.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.replace(temporary, args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(json.dumps({"manifest_sha256": hashlib.sha256(payload).hexdigest()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
