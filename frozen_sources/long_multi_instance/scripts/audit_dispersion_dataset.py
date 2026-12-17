"""Read-only completeness and integrity report for a frozen dataset."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_inv.data.raw_store import _file_sha256


def audit_records(design, root):
    root = Path(root)
    counts = Counter()
    errors = []
    configurations = {row["configuration_id"]: row for row in design["configurations"]}
    for run in design["runs"]:
        record_path = root / "records" / f"{run['run_id']}.json"
        if not record_path.is_file():
            counts["missing"] += 1
            continue
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            expected = configurations[run["configuration_id"]]
            if (record["configuration_id"] != run["configuration_id"]
                    or record["seed"] != run["seed"]
                    or record["split"] != expected["split"]
                    or record["oc_class"] != expected["oc_class"]
                    or any(record[key] != expected[key] for key in
                           ("edf_length_m", "smf_length_m", "pump_mW", "output_fraction"))
                    or any(record[key] != design["metadata"][key] for key in
                           ("source_commit", "simulator_sha256", "matlab_source_sha256",
                            "data_protocol_version", "measurement_version"))
                    or ("batch_engine_sha256" in design["metadata"]
                        and record.get("batch_engine_sha256")
                        != design["metadata"]["batch_engine_sha256"])):
                raise ValueError("identity or source mismatch")
            if record["status"] == "completed":
                relative = record.get("relative_npz")
                if relative:
                    payload = root / relative
                    if not payload.is_file() or _file_sha256(payload) != record.get("file_sha256"):
                        raise ValueError("missing or mismatched NPZ")
                elif record.get("curves_available") is not False:
                    raise ValueError("missing curves without physical failure")
                counts["completed"] += 1
                counts["positive" if record["stable_single_pulse"] else "negative"] += 1
            elif record["status"] == "execution_failed":
                counts["execution_failed"] += 1
            else:
                raise ValueError("unknown status")
        except (KeyError, ValueError, OSError) as exc:
            errors.append(f"{run['run_id']}: {exc}")
    return {**{key: counts[key] for key in
               ("completed", "positive", "negative", "execution_failed", "missing")},
            "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    design = json.loads((args.output_dir / "design.json").read_text(encoding="utf-8"))
    summary = audit_records(design, args.output_dir)
    print(json.dumps(summary, sort_keys=True))
    return int(summary["missing"] > 0 or summary["execution_failed"] > 0 or bool(summary["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
