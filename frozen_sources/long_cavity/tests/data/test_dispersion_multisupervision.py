import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from laser_inv.data.dispersion_compatibility import build_direct_compatible_labels
from laser_inv.data.dispersion_inverse import DispersionInverseDataset
from laser_inv.data.dispersion_multisupervision import CompatibleDispersionDataset


class CompatibleDispersionDatasetTests(unittest.TestCase):
    def _dataset(self, root):
        (root / "records").mkdir()
        (root / "raw").mkdir()
        specifications = [
            ("train-a", "config-a", "train", 15., 11.5, 35.),
            ("train-b", "config-b", "train", 15.01, 11.51, 35.1),
            ("train-c", "config-c", "train", 15.02, 11.52, 35.2),
            ("train-d", "config-d", "train", 16., 12.5, 70.),
            ("validation-a", "config-v", "validation", 15., 11.5, 35.),
        ]
        configurations, runs = [], []
        for index, (run_id, configuration_id, split, edf, smf, pump) in enumerate(
                specifications):
            configurations.append({
                "configuration_id": configuration_id, "split": split,
                "edf_length_m": edf, "smf_length_m": smf,
                "pump_mW": pump, "oc_class": 0, "output_fraction": .05,
            })
            runs.append({"run_id": run_id, "configuration_id": configuration_id,
                         "seed": 23001 + index})
            payload = root / "raw" / f"{run_id}.npz"
            np.savez(
                payload,
                ac_delay_ps=np.array([-1., 0., 1.]),
                autocorrelation=np.array([.2, 1., .2]),
                osa_wavelength_nm=np.array([1565.36, 1565.4, 1565.44]),
                osa_linear_relative=np.array([.4, 1., .4]),
                time_ps=np.array([-1., 0., 1.]),
                time_power_W=np.array([.1, .5, .1]),
                wavelength_nm=np.array([1565.36, 1565.4, 1565.44]),
                spectrum_W_per_nm=np.array([.2, .7, .2]),
                final_field=np.full(3, index + 1, dtype=np.complex64),
                final_rng_state=np.arange(index, index + 4, dtype=np.uint8),
            )
            (root / "records" / f"{run_id}.json").write_text(json.dumps({
                "configuration_id": configuration_id, "seed": 23001 + index,
                "status": "completed", "stable_single_pulse": 1,
                "curves_available": True, "source_commit": "source",
                "data_protocol_version": "protocol",
                "measurement_version": "measurement",
                "relative_npz": payload.relative_to(root).as_posix(),
                "file_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
            }), encoding="utf-8")
        (root / "design.json").write_text(json.dumps({
            "metadata": {"source_commit": "source",
                         "data_protocol_version": "protocol",
                         "measurement_version": "measurement"},
            "configurations": configurations, "runs": runs,
        }), encoding="utf-8")

    def _fixture(self, root, *, split="train", include_physics=True, seed=17):
        self._dataset(root)
        artifact = build_direct_compatible_labels(root)
        base = DispersionInverseDataset(root, split, include_physics=include_physics)
        return base, artifact, CompatibleDispersionDataset(base, artifact, seed=seed)

    def test_preserves_observation_and_uses_one_complete_target(self):
        with tempfile.TemporaryDirectory() as directory:
            base, artifact, multi = self._fixture(Path(directory))
            observation = base[0]
            item = multi[0]
            target_index = next(index for index in range(len(base))
                                if base[index]["run_id"] == item["target_run_id"])
            target = base[target_index]

            self.assertEqual(item["observation_run_id"], "train-a")
            self.assertIn(item["target_run_id"],
                          artifact["labels_by_observation"]["train-a"])
            self.assertEqual(item["physics_source_run_id"], item["target_run_id"])
            for field in ("time", "spectrum"):
                for actual, expected in zip(item[field], observation[field]):
                    self.assertTrue(torch.equal(actual, expected))
            for field in observation["physics"]:
                self.assertTrue(torch.equal(item["physics"][field],
                                            observation["physics"][field]))
            self.assertTrue(torch.equal(item["parameters"], target["parameters"]))
            self.assertEqual(item["oc_class"], target["oc_class"])
            self.assertTrue(torch.equal(item["warm_start"]["final_field"],
                                        target["physics"]["final_field"]))
            self.assertTrue(torch.equal(item["warm_start"]["final_rng_state"],
                                        target["physics"]["final_rng_state"]))

    def test_samples_modes_then_labels_with_one_private_generator(self):
        with tempfile.TemporaryDirectory() as directory:
            base, artifact, multi = self._fixture(Path(directory), seed=29)
            labels = artifact["labels_by_observation"]["train-a"]
            by_mode = {}
            for label in labels:
                by_mode.setdefault(artifact["mode_ids"]["train-a"][label], []).append(label)
            modes = [sorted(by_mode[mode]) for mode in sorted(by_mode)]
            self.assertEqual(sorted(map(len, modes)), [1, 3])
            expected_generator = torch.Generator().manual_seed(29)
            expected, expected_modes = [], []
            for _ in range(40):
                mode_index = int(torch.randint(len(modes), (1,),
                                               generator=expected_generator))
                label_index = int(torch.randint(len(modes[mode_index]), (1,),
                                                generator=expected_generator))
                expected.append(modes[mode_index][label_index])
                expected_modes.append(mode_index)
            actual = [multi[0]["target_run_id"] for _ in range(40)]
            self.assertEqual(actual, expected)
            self.assertEqual(set(expected_modes), {0, 1})

    def test_seed_and_rng_state_restore_exact_future_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, multi = self._fixture(Path(directory), seed=41)
            for _ in range(7):
                multi[0]
            state = multi.get_supervision_rng_state()
            expected = [multi[0]["target_run_id"] for _ in range(20)]
            multi.set_supervision_rng_state(state)
            self.assertEqual([multi[0]["target_run_id"] for _ in range(20)], expected)
            multi.set_supervision_seed(41)
            restarted = [multi[0]["target_run_id"] for _ in range(20)]
            multi.set_supervision_seed(41)
            self.assertEqual([multi[0]["target_run_id"] for _ in range(20)], restarted)

    def test_strategy_a_expands_every_observation_label_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            base, artifact, _ = self._fixture(Path(directory))
            multi = CompatibleDispersionDataset(base, artifact, seed=17,
                                                strategy="A")
            expected = {(observation, label)
                        for observation, labels in
                        artifact["labels_by_observation"].items()
                        for label in labels}
            actual = {(multi[index]["observation_run_id"],
                       multi[index]["target_run_id"])
                      for index in range(len(multi))}
            self.assertEqual(actual, expected)
            self.assertEqual(len(multi), len(expected))

    def test_strategies_c_and_d_return_complete_weighted_target_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            base, artifact, _ = self._fixture(Path(directory))
            labels = artifact["labels_by_observation"]["train-a"]
            edge_errors = {
                (edge["observation_run_id"], edge["label_run_id"]):
                max(edge["errors"].values())
                for edge in artifact["edges"]
            }
            for strategy in ("C", "D"):
                with self.subTest(strategy=strategy):
                    item = CompatibleDispersionDataset(
                        base, artifact, seed=17, strategy=strategy)[0]
                    self.assertEqual(item["compatible_target_run_ids"], labels)
                    self.assertEqual(tuple(item["compatible_parameters"].shape),
                                     (len(labels), 3))
                    self.assertEqual(tuple(item["compatible_oc_class"].shape),
                                     (len(labels),))
                    self.assertAlmostEqual(float(item["compatible_weights"].sum()),
                                           1.0)
                    if strategy == "C":
                        expected = torch.full((len(labels),), 1 / len(labels))
                    else:
                        raw = [1.0 if label == "train-a" else math.exp(
                            -edge_errors[("train-a", label)] / .05)
                               for label in labels]
                        expected = torch.tensor(raw) / sum(raw)
                    self.assertTrue(torch.allclose(item["compatible_weights"],
                                                   expected))
                    selected = int(item["physics_target_index"])
                    self.assertEqual(item["target_run_id"], labels[selected])

    def test_all_strategies_keep_singleton_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            artifact = build_direct_compatible_labels(root)
            artifact["labels_by_observation"]["train-a"] = ["train-a"]
            artifact["mode_ids"]["train-a"] = {"train-a": "mode-000"}
            base = DispersionInverseDataset(root, "train", include_physics=True)
            with mock.patch(
                    "laser_inv.data.dispersion_multisupervision."
                    "validate_direct_compatible_labels"):
                for strategy in "ABCD":
                    with self.subTest(strategy=strategy):
                        multi = CompatibleDispersionDataset(
                            base, artifact, seed=17, strategy=strategy)
                        indices = range(len(multi)) if strategy == "A" else (0,)
                        item = next(multi[index] for index in indices
                                    if multi[index]["observation_run_id"] == "train-a")
                        self.assertEqual(item["target_run_id"], "train-a")
                        if strategy in "CD":
                            self.assertEqual(item["compatible_target_run_ids"],
                                             ["train-a"])
                            self.assertEqual(item["compatible_weights"].tolist(),
                                             [1.0])

    def test_rejects_non_train_or_physics_free_base(self):
        for split, include_physics, message in (
                ("validation", True, "train"), ("train", False, "physics")):
            with self.subTest(split=split, include_physics=include_physics):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    self._dataset(root)
                    artifact = build_direct_compatible_labels(root)
                    base = DispersionInverseDataset(
                        root, split, include_physics=include_physics)
                    with self.assertRaisesRegex(ValueError, message):
                        CompatibleDispersionDataset(base, artifact)

    def test_fails_closed_on_artifact_identity_or_label_mismatch(self):
        mutations = (
            lambda artifact: artifact.update(protocol="wrong"),
            lambda artifact: artifact["dataset"].update(design_sha256="0" * 64),
            lambda artifact: artifact["records"]["train-a"].update(
                payload_sha256="0" * 64),
            lambda artifact: artifact["labels_by_observation"]["train-a"].remove(
                "train-a"),
            lambda artifact: artifact["mode_ids"]["train-a"].update(
                invented="mode-000"),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self._dataset(root)
                artifact = build_direct_compatible_labels(root)
                mutate(artifact)
                base = DispersionInverseDataset(root, "train", include_physics=True)
                with self.assertRaises(ValueError):
                    CompatibleDispersionDataset(base, artifact)

    def test_rejects_mutated_or_substituted_base_rows(self):
        mutations = (
            lambda base: base.rows.pop(),
            lambda base: base.rows.append(base.rows[0]),
            lambda base: base.rows.__setitem__(
                0, (base.rows[0][0], base.rows[1][1],
                    base.rows[0][2], base.rows[0][3])),
            lambda base: base.rows.__setitem__(
                0, ({**base.rows[0][0], "configuration_id": "config-b"},
                    *base.rows[0][1:])),
            lambda base: base.rows[0][0].update(edf_length_m=99.),
            lambda base: base.rows[0][0].update(oc_class=7),
            lambda base: base.rows[0][0].update(oc_class=.5),
            lambda base: base.rows[0][0].update(oc_class=True),
            lambda base: base.rows[0][0].update(oc_class=float("nan")),
            lambda base: base.rows[0][0].update(oc_class=float("inf")),
            lambda base: base.rows.__setitem__(
                0, (*base.rows[0][:3],
                    {**base.rows[0][3], "file_sha256": "0" * 64})),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self._dataset(root)
                artifact = build_direct_compatible_labels(root)
                base = DispersionInverseDataset(root, "train", include_physics=True)
                mutate(base)
                with self.assertRaisesRegex(ValueError, "base record identity"):
                    CompatibleDispersionDataset(base, artifact)

        class SubstitutedDataset(DispersionInverseDataset):
            pass

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._dataset(root)
            artifact = build_direct_compatible_labels(root)
            base = SubstitutedDataset(root, "train", include_physics=True)
            with self.assertRaisesRegex(ValueError, "base dataset type"):
                CompatibleDispersionDataset(base, artifact)

    def test_rejects_worker_process_access(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, multi = self._fixture(Path(directory))
            with mock.patch("torch.utils.data.get_worker_info", return_value=object()):
                with self.assertRaisesRegex(RuntimeError, "single-process"):
                    multi[0]


if __name__ == "__main__":
    unittest.main()
