import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from laser_inv.data.dispersion_compatibility import (
    _sorted_relative_neighbors,
    build_direct_compatible_labels,
    direct_errors,
    validate_direct_compatible_labels,
)
from scripts.build_dispersion_compatible_labels import main


class DispersionCompatibilityTests(unittest.TestCase):
    def test_sorted_relative_neighbors_match_exhaustive_threshold(self):
        values = np.array([1.08, 0., 1.00, 1.04, 2.00])
        actual = _sorted_relative_neighbors(values, .05)
        expected = [
            {candidate for candidate, value in enumerate(values)
             if abs(value - observation) / max(abs(observation), 1e-30) <= .05}
            for observation in values
        ]
        self.assertEqual([set(indices) for indices in actual], expected)

    def _dataset(self, root, *, duplicate=False, corrupt=False, nonfinite=False,
                 noise_variant=False):
        (root / "records").mkdir()
        (root / "raw").mkdir()
        specs = [
            ("train-a", "config-a", "train", 0, 1.00, False),
            ("train-b", "config-b", "train", 0, 1.04, False),
            ("train-c", "config-c", "train", 1, 1.00, True),
            ("train-d", "config-d", "train", 0, 1.08, False),
            ("validation-a", "config-v", "validation", 0, 1.00, False),
            ("test-a", "config-t", "test", 0, 1.00, False),
        ]
        configurations, runs = [], []
        for index, (run_id, configuration_id, split, oc_class, scale, bad_osa) in enumerate(specs):
            configurations.append({
                "configuration_id": configuration_id,
                "split": split,
                "edf_length_m": 15.0 + index * .01,
                "smf_length_m": 11.5 + index * .01,
                "pump_mW": 35.0 + index * .1,
                "oc_class": oc_class,
                "output_fraction": (oc_class + 1) * .05,
            })
            runs.append({"run_id": run_id, "configuration_id": configuration_id,
                         "seed": 23001 + index})
            ac = np.array([.2, 1., .2]) * scale
            osa = np.array([.4, 1., .4]) * scale
            if bad_osa:
                osa = np.array([.05, 1., .05])
            if nonfinite and run_id == "train-a":
                ac[0] = np.nan
            npz = root / "raw" / f"{run_id}.npz"
            np.savez(
                npz,
                ac_delay_ps=np.array([-1., 0., 1.]), autocorrelation=ac,
                osa_wavelength_nm=np.array([1565.36, 1565.4, 1565.44]),
                osa_linear_relative=osa,
                time_ps=np.array([-1., 0., 1.]),
                time_power_W=np.array([.1, .5, .1]) * scale,
                wavelength_nm=np.array([1565.36, 1565.4, 1565.44]),
                spectrum_W_per_nm=np.array([.2, .7, .2]) * scale,
                final_field=np.ones(3, dtype=np.complex64),
                final_rng_state=np.arange(4, dtype=np.uint8),
            )
            digest = hashlib.sha256(npz.read_bytes()).hexdigest()
            (root / "records" / f"{run_id}.json").write_text(json.dumps({
                "configuration_id": configuration_id,
                "seed": 23001 + index,
                "status": "completed",
                "stable_single_pulse": 1,
                "curves_available": True,
                "source_commit": "source",
                "data_protocol_version": "protocol",
                "measurement_version": "measurement",
                "relative_npz": npz.relative_to(root).as_posix(),
                "file_sha256": "0" * 64 if corrupt and run_id == "train-a" else digest,
            }), encoding="utf-8")
        if noise_variant:
            source = np.load(root / "raw/train-a.npz", allow_pickle=False)
            npz = root / "raw/train-a-noise.npz"
            np.savez(npz, **{name: source[name] for name in source.files})
            source.close()
            runs.append({"run_id": "train-a-noise", "configuration_id": "config-a",
                         "seed": 24000})
            (root / "records/train-a-noise.json").write_text(json.dumps({
                "configuration_id": "config-a", "seed": 24000,
                "status": "completed", "stable_single_pulse": 1,
                "curves_available": True, "source_commit": "source",
                "data_protocol_version": "protocol",
                "measurement_version": "measurement",
                "relative_npz": "raw/train-a-noise.npz",
                "file_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
            }), encoding="utf-8")
        if duplicate:
            runs.append(dict(runs[0]))
        (root / "design.json").write_text(json.dumps({
            "metadata": {
                "source_commit": "source",
                "data_protocol_version": "protocol",
                "measurement_version": "measurement",
            },
            "configurations": configurations,
            "runs": runs,
        }), encoding="utf-8")

    def test_builds_only_direct_train_edges_with_six_error_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            artifact = build_direct_compatible_labels(root, threshold=.05, chunk_size=2)
            self.assertEqual(artifact["protocol"], "dispersion-direct-compatible-v1")
            self.assertEqual(artifact["labels_by_observation"]["train-a"],
                             ["train-a", "train-b"])
            self.assertEqual(artifact["labels_by_observation"]["train-c"], ["train-c"])
            encoded = json.dumps(artifact)
            self.assertNotIn("validation-a", encoded)
            self.assertNotIn("test-a", encoded)
            self.assertEqual(artifact["audit"]["split_crossings"], 0)
            edge = next(row for row in artifact["edges"]
                        if row["observation_run_id"] == "train-a"
                        and row["label_run_id"] == "train-b")
            self.assertEqual(set(edge["errors"]), {
                "autocorrelation", "osa", "i0_time", "i0_spectrum",
                "width_time", "width_spectrum",
            })
            for name in ("autocorrelation", "osa", "i0_time", "i0_spectrum"):
                self.assertAlmostEqual(edge["errors"][name], .04, places=5)
            self.assertAlmostEqual(edge["errors"]["width_time"], 0., places=5)
            self.assertAlmostEqual(edge["errors"]["width_spectrum"], 0., places=5)
            self.assertNotIn("train-c", artifact["labels_by_observation"]["train-a"])
            self.assertTrue(all(edge["observation_run_id"] != edge["label_run_id"]
                                for edge in artifact["edges"]))
            self.assertEqual(artifact["audit"]["direct_edges"], 4)

    def test_direct_relation_does_not_gain_transitive_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            artifact = build_direct_compatible_labels(root, threshold=.05, chunk_size=1)
            self.assertEqual(artifact["labels_by_observation"]["train-a"],
                             ["train-a", "train-b"])
            self.assertIn("train-d", artifact["labels_by_observation"]["train-b"])
            self.assertNotIn("train-d", artifact["labels_by_observation"]["train-a"])

    def test_chunk_size_does_not_change_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            self.assertEqual(build_direct_compatible_labels(root, chunk_size=1),
                             build_direct_compatible_labels(root, chunk_size=3))

    def test_does_not_copy_labels_between_noise_runs_of_one_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root, noise_variant=True)
            artifact = build_direct_compatible_labels(root)
            self.assertNotIn("train-a-noise",
                             artifact["labels_by_observation"]["train-a"])
            self.assertNotIn("train-a",
                             artifact["labels_by_observation"]["train-a-noise"])

    def test_rejects_distinct_configuration_ids_with_duplicate_complete_tuple(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            design_path = root / "design.json"
            design = json.loads(design_path.read_text(encoding="utf-8"))
            by_id = {row["configuration_id"]: row for row in design["configurations"]}
            for name in ("edf_length_m", "smf_length_m", "pump_mW", "oc_class"):
                by_id["config-b"][name] = by_id["config-a"][name]
            design_path.write_text(json.dumps(design), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate complete parameter tuple"):
                build_direct_compatible_labels(root)

    def test_direct_errors_reject_axis_mismatch(self):
        observation = self._in_memory_item(np.array([-1., 0., 1.]))
        candidate = self._in_memory_item(np.array([-1., 0., 10.]))
        with self.assertRaisesRegex(ValueError, "axes differ"):
            direct_errors(observation, candidate)

    @staticmethod
    def _in_memory_item(axis):
        import torch
        axis = torch.tensor(axis, dtype=torch.float64)
        curve = torch.tensor([.2, 1., .2], dtype=torch.float64)
        wavelength = torch.tensor([1565.36, 1565.4, 1565.44], dtype=torch.float64) * 1e-9
        return {
            "time": (axis * 1e-12, curve, torch.ones(3, dtype=torch.bool)),
            "spectrum": (wavelength, curve, torch.ones(3, dtype=torch.bool)),
            "physics": {
                "time_ps": axis, "time_power_W": curve,
                "wavelength_nm": wavelength / 1e-9,
                "spectrum_W_per_nm": curve,
            },
        }

    def test_rejects_nonfinite_curve(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root, nonfinite=True)
            with self.assertRaisesRegex(ValueError, "nonfinite|invalid measurement"):
                build_direct_compatible_labels(root)

    def test_rejects_duplicate_run_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root, duplicate=True)
            with self.assertRaisesRegex(ValueError, "duplicate run_id"):
                build_direct_compatible_labels(root)

    def test_rejects_payload_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root, corrupt=True)
            with self.assertRaisesRegex(ValueError, "hash"):
                build_direct_compatible_labels(root)

    def test_validation_rejects_missing_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            artifact = build_direct_compatible_labels(root)
            artifact["labels_by_observation"]["train-a"].remove("train-a")
            with self.assertRaisesRegex(ValueError, "missing original"):
                validate_direct_compatible_labels(artifact, root)

    def test_validation_rejects_non_train_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            artifact = build_direct_compatible_labels(root)
            artifact["edges"].append({
                "observation_run_id": "train-a", "label_run_id": "validation-a",
                "errors": {name: 0. for name in (
                    "autocorrelation", "osa", "i0_time", "i0_spectrum",
                    "width_time", "width_spectrum")},
            })
            with self.assertRaisesRegex(ValueError, "train endpoint"):
                validate_direct_compatible_labels(artifact, root)

    def test_validation_rejects_each_falsified_audit_group(self):
        mutations = {
            "train_records": 0,
            "direct_edges": 999,
            "singleton_rate": -1.,
            "split_crossings": 1,
            "oc_counts": {},
            "label_set_size": {"min": 0, "max": 0, "mean": 0.},
            "parameter_ranges": {},
        }
        for field, value in mutations.items():
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self._dataset(root)
                artifact = build_direct_compatible_labels(root)
                artifact["audit"][field] = value
                with self.assertRaisesRegex(ValueError, "audit"):
                    validate_direct_compatible_labels(artifact, root)

    def test_validation_rejects_nonfinite_or_nonfrozen_scalars(self):
        mutations = (("threshold", float("nan")),
                     ("threshold", "0.05"),
                     ("threshold", .5),
                     ("threshold", .04),
                     ("separation", float("inf")),
                     ("separation", "0.025"),
                     ("separation", .03))
        for field, value in mutations:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self._dataset(root)
                artifact = build_direct_compatible_labels(root)
                artifact[field] = value
                with self.assertRaisesRegex(ValueError, "threshold|separation"):
                    validate_direct_compatible_labels(artifact, root)

    def test_builder_rejects_nonprotocol_thresholds(self):
        for threshold in (.5, .04):
            with self.subTest(threshold=threshold), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self._dataset(root)
                with self.assertRaisesRegex(ValueError, "threshold.*0.05"):
                    build_direct_compatible_labels(root, threshold=threshold)

    def test_cli_atomically_writes_and_rereads_valid_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            output = root / "compatible.json"
            self.assertEqual(main(["--dataset-dir", str(root), "--output", str(output),
                                   "--chunk-size", "2"]), 0)
            artifact = json.loads(output.read_text(encoding="utf-8"))
            validate_direct_compatible_labels(artifact, root)
            self.assertFalse(list(root.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
