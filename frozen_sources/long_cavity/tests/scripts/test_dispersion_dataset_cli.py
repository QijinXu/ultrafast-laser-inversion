import json
from pathlib import Path
import tempfile
import unittest

from laser_inv.data.dispersion_design import build_dispersion_design
from scripts.launch_dispersion_dataset import select_run_groups, select_runs
from scripts.audit_dispersion_dataset import audit_records


class DispersionDatasetCliTests(unittest.TestCase):
    def test_shards_keep_all_seeds_of_each_configuration_together(self):
        design = build_dispersion_design()
        shards = [select_runs(design, index, 8) for index in range(8)]
        all_runs = [row for shard in shards for row in shard]
        self.assertEqual(len(all_runs), 10400)
        self.assertEqual(len({row["run_id"] for row in all_runs}), 10400)
        owners = {}
        for index, shard in enumerate(shards):
            for row in shard:
                previous = owners.setdefault(row["configuration_id"], index)
                self.assertEqual(previous, index)

    def test_oc_batch_shards_keep_eight_classes_of_a_point_and_seed_together(self):
        design = build_dispersion_design()
        groups = [group for index in range(8)
                  for group in select_run_groups(design, index, 8)]
        self.assertEqual(len(groups), 1300)
        self.assertEqual(sum(len(group) for group in groups), 10400)
        for group in groups:
            self.assertEqual(len(group), 8)
            self.assertEqual(len({row["continuous_point_id"] for row in group}), 1)
            self.assertEqual(len({row["seed"] for row in group}), 1)

    def test_auditor_counts_missing_and_completed_negative(self):
        design = {
            "metadata": {"design_version": "dispersion-four-parameter-v1", "source_commit": "test-source",
                         "simulator_sha256": "sim", "matlab_source_sha256": "source",
                         "data_protocol_version": "protocol", "measurement_version": "measurement"},
            "configurations": [{"configuration_id": "a", "split": "train", "oc_class": 0,
                                "edf_length_m": 15.0, "smf_length_m": 11.5,
                                "pump_mW": 35.0, "output_fraction": 0.05}],
            "runs": [{"run_id": "a-1", "configuration_id": "a", "seed": 1},
                     {"run_id": "a-2", "configuration_id": "a", "seed": 2}],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "records").mkdir()
            (root / "records/a-1.json").write_text(json.dumps({
                "configuration_id": "a", "seed": 1, "split": "train", "oc_class": 0,
                "source_commit": "test-source", "simulator_sha256": "sim",
                "matlab_source_sha256": "source", "data_protocol_version": "protocol",
                "measurement_version": "measurement", "edf_length_m": 15.0,
                "smf_length_m": 11.5, "pump_mW": 35.0, "output_fraction": 0.05,
                "status": "completed",
                "stable_single_pulse": 0, "curves_available": False,
                "relative_npz": None}), encoding="utf-8")
            summary = audit_records(design, root)
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["negative"], 1)
        self.assertEqual(summary["missing"], 1)
        self.assertEqual(summary["execution_failed"], 0)
        self.assertEqual(summary["errors"], [])

    def test_auditor_rejects_mismatched_physics_source(self):
        design = {"metadata": {"source_commit": "commit", "simulator_sha256": "expected",
                               "matlab_source_sha256": "source",
                               "data_protocol_version": "protocol", "measurement_version": "measurement"},
                  "configurations": [{"configuration_id": "a", "split": "train", "oc_class": 0,
                                      "edf_length_m": 15.0, "smf_length_m": 11.5,
                                      "pump_mW": 35.0, "output_fraction": 0.05}],
                  "runs": [{"run_id": "a-1", "configuration_id": "a", "seed": 1}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "records").mkdir()
            (root / "records/a-1.json").write_text(json.dumps({
                **design["configurations"][0], "seed": 1, "status": "completed",
                "source_commit": "commit", "simulator_sha256": "wrong",
                "matlab_source_sha256": "source", "data_protocol_version": "protocol",
                "measurement_version": "measurement", "stable_single_pulse": 0,
                "curves_available": False, "relative_npz": None}), encoding="utf-8")
            summary = audit_records(design, root)
        self.assertEqual(summary["completed"], 0)
        self.assertEqual(len(summary["errors"]), 1)


if __name__ == "__main__":
    unittest.main()
