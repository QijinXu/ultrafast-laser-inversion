import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from laser_inv.evaluation.dispersion_freeze import (
    build_test_manifest, build_validation_manifest, validate_freeze_manifest,
    validate_test_manifest,
)
from scripts.build_dispersion_freeze_manifest import main
from scripts.select_dispersion_single_baseline import select_single_baseline


class DispersionFreezeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "records").mkdir()
        (self.root / "raw").mkdir()
        configurations = []
        runs = []
        for oc in range(8):
            for index in range(13):
                configuration_id = f"config-{oc}-{index}"
                split = ("validation" if index < 5 else
                         "train" if index == 5 else "test")
                configurations.append({
                    "configuration_id": configuration_id, "split": split,
                    "oc_class": oc, "edf_length_m": 15.0,
                    "smf_length_m": 11.5, "pump_mW": 35.0,
                })
                run_id = f"{configuration_id}-23001"
                runs.append({"run_id": run_id, "configuration_id": configuration_id,
                             "seed": 23001})
                payload = self.root / "raw" / f"{run_id}.npz"
                np.savez(payload,
                         ac_delay_ps=np.array([0.]), autocorrelation=np.array([1.]),
                         osa_wavelength_nm=np.array([1565.4]),
                         osa_linear_relative=np.array([1.]),
                         time_ps=np.array([0.]), time_power_W=np.array([1.]),
                         wavelength_nm=np.array([1565.4]),
                         spectrum_W_per_nm=np.array([1.]),
                         final_field=np.ones(1, dtype=np.complex64),
                         final_rng_state=np.zeros(1, dtype=np.uint8))
                (self.root / "records" / f"{run_id}.json").write_text(json.dumps({
                    "configuration_id": configuration_id, "seed": 23001,
                    "status": "completed", "stable_single_pulse": 1,
                    "curves_available": True, "source_commit": "source",
                    "data_protocol_version": "protocol",
                    "measurement_version": "measurement",
                    "relative_npz": payload.relative_to(self.root).as_posix(),
                    "file_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
                }), encoding="utf-8")
        (self.root / "design.json").write_text(json.dumps({
            "metadata": {"source_commit": "source",
                         "data_protocol_version": "protocol",
                         "measurement_version": "measurement"},
            "configurations": configurations, "runs": runs,
        }), encoding="utf-8")

    def test_manifest_is_deterministic_and_stratified(self):
        manifest = build_validation_manifest(self.root, per_class=4, seed=20260927)
        self.assertEqual(len(manifest["run_ids"]), 32)
        self.assertEqual(manifest["oc_counts"], {str(i): 4 for i in range(8)})
        self.assertEqual(manifest["num_samples"], 50)
        self.assertEqual(manifest["seeds"], [20261001, 20261002, 20261003])
        expected = [run_id for oc in range(8) for run_id in sorted(
            (f"config-{oc}-{index}-23001" for index in range(5)),
            key=lambda value: hashlib.sha256(f"20260927:{value}".encode()).hexdigest())[:4]]
        self.assertEqual(manifest["run_ids"], expected)
        self.assertEqual(manifest, build_validation_manifest(self.root, per_class=4, seed=20260927))
        self.assertEqual(validate_freeze_manifest(manifest, self.root), manifest["run_ids"])

    def test_test_manifest_selects_exactly_fifty_stratified_records(self):
        manifest = build_test_manifest(self.root, total=50, seed=20260929)
        self.assertEqual(len(manifest["run_ids"]), 50)
        self.assertEqual(sum(manifest["oc_counts"].values()), 50)
        self.assertEqual(sorted(manifest["oc_counts"].values()), [6] * 6 + [7] * 2)
        self.assertEqual(manifest["eligible_pool_count"], 56)
        self.assertEqual(manifest, build_test_manifest(
            self.root, total=50, seed=20260929))
        self.assertEqual(validate_test_manifest(manifest, self.root),
                         manifest["run_ids"])

    def test_manifest_rejects_duplicate_nonvalidation_and_changed_hash(self):
        manifest = build_validation_manifest(self.root)
        for field, value in (
            ("run_ids", [manifest["run_ids"][0]] * 32),
            ("run_ids", [{"unexpected": "object"}, *manifest["run_ids"][1:]]),
            ("run_ids", ["config-0-5-23001", *manifest["run_ids"][1:]]),
            ("payload_sha256", ["0" * 64, *manifest["payload_sha256"][1:]]),
        ):
            changed = {**manifest, field: value}
            with self.subTest(field=field, value=value[0]), self.assertRaises(ValueError):
                validate_freeze_manifest(changed, self.root)

    def test_manifest_rejects_fifth_valid_record_in_same_class(self):
        manifest = build_validation_manifest(self.root)
        replacement = next(f"config-0-{index}-23001" for index in range(5)
                           if f"config-0-{index}-23001" not in manifest["run_ids"])
        digest = json.loads((self.root / "records" / f"{replacement}.json").read_text(
            encoding="utf-8"))["file_sha256"]
        changed = {**manifest,
                   "run_ids": [replacement, *manifest["run_ids"][1:]],
                   "payload_sha256": [digest, *manifest["payload_sha256"][1:]]}
        with self.assertRaises(ValueError):
            validate_freeze_manifest(changed, self.root)

    def test_manifest_rejects_same_class_reordering(self):
        manifest = build_validation_manifest(self.root)
        run_ids = manifest["run_ids"].copy()
        hashes = manifest["payload_sha256"].copy()
        run_ids[0], run_ids[1] = run_ids[1], run_ids[0]
        hashes[0], hashes[1] = hashes[1], hashes[0]
        with self.assertRaises(ValueError):
            validate_freeze_manifest({**manifest, "run_ids": run_ids,
                                      "payload_sha256": hashes}, self.root)

    def test_manifest_records_design_provenance(self):
        manifest = build_validation_manifest(self.root)
        for field, value in (("source_commit", "source"),
                             ("data_protocol_version", "protocol"),
                             ("measurement_version", "measurement")):
            with self.subTest(field=field):
                self.assertEqual(manifest[field], value)

    def test_manifest_rejects_internally_consistent_dataset_provenance_change(self):
        manifest = build_validation_manifest(self.root)
        design_path = self.root / "design.json"
        original_design = design_path.read_bytes()
        records = {path: path.read_bytes() for path in (self.root / "records").glob("*.json")}
        for field in ("source_commit", "data_protocol_version", "measurement_version"):
            with self.subTest(field=field):
                try:
                    design = json.loads(original_design)
                    design["metadata"][field] = "changed"
                    design_path.write_text(json.dumps(design), encoding="utf-8")
                    for path, raw in records.items():
                        record = json.loads(raw)
                        record[field] = "changed"
                        path.write_text(json.dumps(record), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        validate_freeze_manifest(manifest, self.root)
                finally:
                    design_path.write_bytes(original_design)
                    for path, raw in records.items():
                        path.write_bytes(raw)

    def test_manifest_rejects_changed_frozen_fields(self):
        manifest = build_validation_manifest(self.root)
        for field, value in (("protocol", "other"), ("selection_seed", 1),
                             ("oc_counts", {str(i): 3 for i in range(8)}),
                             ("num_samples", 49), ("seeds", [1]),
                             ("error_threshold", 0.1), ("separation", 0.1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_freeze_manifest({**manifest, field: value}, self.root)

    def test_insufficient_validation_records_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "insufficient"):
            build_validation_manifest(self.root, per_class=6)

    def test_cli_writes_valid_manifest_without_replacing_changed_freeze(self):
        path = self.root / "freeze.json"
        self.assertEqual(main(["--dataset-dir", str(self.root), "--output", str(path)]), 0)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(validate_freeze_manifest(manifest, self.root), manifest["run_ids"])
        original = path.read_bytes()
        self.assertEqual(main(["--dataset-dir", str(self.root), "--output", str(path)]), 0)
        self.assertEqual(path.read_bytes(), original)
        changed = {**manifest, "selection_seed": 1}
        path.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "existing"):
            main(["--dataset-dir", str(self.root), "--output", str(path)])
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), changed)

    def test_single_baseline_requires_coverage_and_uses_lexicographic_order(self):
        rows = [
            {"name": "ineligible", "complete": True, "finite": True,
             "coverage_5pct": .628, "success_3": 1., "success_1": 1.,
             "median_separated": 9., "valid_rate": .9,
             "ranked_valid_rate": .9, "median_best_score": .01, "step": 100000},
            {"name": "robust", "complete": True, "finite": True,
             "coverage_5pct": .64, "success_3": .75, "success_1": 1.,
             "median_separated": 4., "valid_rate": .09,
             "ranked_valid_rate": .5, "median_best_score": .16, "step": 200000},
            {"name": "yield", "complete": True, "finite": True,
             "coverage_5pct": .67, "success_3": .75, "success_1": .75,
             "median_separated": 5., "valid_rate": .15,
             "ranked_valid_rate": .5, "median_best_score": .14, "step": 120000},
        ]
        winner = select_single_baseline(rows, generation_coverage_5pct=.679)
        self.assertEqual(winner["name"], "robust")
        self.assertFalse(rows[0]["eligible"])
        self.assertTrue(rows[1]["eligible"])

    def test_single_baseline_accepts_exact_five_point_coverage_boundary(self):
        row = {"name": "boundary", "complete": True, "finite": True,
               "coverage_5pct": .629, "success_3": .5, "success_1": .75,
               "median_separated": 2., "valid_rate": .1,
               "ranked_valid_rate": .5, "median_best_score": .2,
               "step": 120000}
        self.assertEqual(select_single_baseline(
            [row], generation_coverage_5pct=.679)["name"], "boundary")

    def test_single_baseline_fails_closed_and_breaks_ties_by_earlier_step(self):
        base = {"complete": True, "finite": True, "coverage_5pct": .7,
                "success_3": .5, "success_1": .75, "median_separated": 2.,
                "valid_rate": .1, "ranked_valid_rate": .5,
                "median_best_score": .2}
        rows = [{**base, "name": "late", "step": 200000},
                {**base, "name": "early", "step": 120000},
                {**base, "name": "missing", "step": 100000,
                 "complete": False}]
        self.assertEqual(select_single_baseline(
            rows, generation_coverage_5pct=.679)["name"], "early")
        self.assertFalse(rows[2]["eligible"])
        with self.assertRaisesRegex(ValueError, "no eligible"):
            select_single_baseline([{**base, "name": "bad", "step": 1,
                                     "finite": False}], .679)
        with self.assertRaisesRegex(ValueError, "no eligible"):
            select_single_baseline([{**base, "name": "nan", "step": 1,
                                     "success_3": float("nan")}], .679)


if __name__ == "__main__":
    unittest.main()
