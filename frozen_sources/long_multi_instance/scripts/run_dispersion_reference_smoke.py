"""Run the frozen full-resolution reference configuration once."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laser_inv.data.dispersion_store import generate_dispersion_run
from laser_inv.simulator.dispersion_laser import DispersionLaserConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    configuration = {
        "configuration_id": "reference-15-11p5-0p10-35",
        "continuous_point_id": "anchor-00",
        "split": "test",
        "is_anchor": True,
        "edf_length_m": 15.0,
        "smf_length_m": 11.5,
        "pump_mW": 35.0,
        "oc_class": 1,
        "output_fraction": 0.10,
    }
    record = generate_dispersion_run(
        configuration, 23201, args.output_dir, config=DispersionLaserConfig(),
        source_commit=args.source_commit, device=args.device)
    print(record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
