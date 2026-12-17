import contextlib
import hashlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock

import torch

from scripts.train_dispersion_inverse import (
    load_checkpoint,
    load_checkpoint_payload,
    save_checkpoint,
)
from scripts.train_dispersion_physics import (
    load_supervision_dataset,
    parse_args,
    physical_updates,
    uses_physics,
)
from laser_inv.training.dispersion_physics import posterior_supervision_terms


class _Dataset:
    def __init__(self, targets):
        self.targets = targets

    def __len__(self):
        return 1

    def __getitem__(self, _):
        return {"target_run_id": self.targets.pop(0),
                "parameters": torch.zeros(3), "oc_class": 0}


class _StatefulDataset:
    def __init__(self, seed):
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return 4

    def __getitem__(self, index):
        target = int(torch.randint(100, (1,), generator=self.generator))
        return {"target_run_id": f"{index}:{target}",
                "parameters": torch.zeros(3), "oc_class": 0}

    def get_supervision_rng_state(self):
        return self.generator.get_state()

    def set_supervision_rng_state(self, state):
        self.generator.set_state(state)


class _UnsupportedCheckpointValue:
    pass


class DispersionMultisupervisionTrainingTests(unittest.TestCase):
    def test_cli_requires_exact_supervision_artifact_combination(self):
        required = ["--dataset-dir", "data", "--checkpoint", "base.pt",
                    "--output-dir", "out"]
        self.assertEqual(parse_args(required).supervision, "single")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(required + ["--supervision", "compatible"])
            with self.assertRaises(SystemExit):
                parse_args(required + ["--compatible-labels", "labels.json"])
            with self.assertRaises(SystemExit):
                parse_args(required + ["--supervision", "compatible",
                                       "--compatible-labels", "labels.json"])
            with self.assertRaises(SystemExit):
                parse_args(required + ["--compatible-strategy", "A"])
        compatible = parse_args(required + [
            "--supervision", "compatible", "--compatible-labels", "labels.json",
            "--compatible-strategy", "D"])
        self.assertEqual(compatible.compatible_strategy, "D")
        self.assertEqual(parse_args(required + ["--physics-every", "0"])
                         .physics_every, 0)
        self.assertFalse(uses_physics(1, 0))

    def test_loader_binds_exact_artifact_bytes_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            path.write_text(json.dumps({"protocol": "wrong"}), encoding="utf-8")
            with mock.patch("scripts.train_dispersion_physics.DispersionInverseDataset",
                            return_value=object()), mock.patch(
                    "scripts.train_dispersion_physics.CompatibleDispersionDataset",
                    side_effect=ValueError("invalid compatible-label protocol")):
                with self.assertRaisesRegex(ValueError, "protocol"):
                    load_supervision_dataset(Path(directory), "compatible", path,
                                             "B", 7)

            payload = {"protocol": "dispersion-direct-compatible-v1"}
            path.write_text(json.dumps(payload), encoding="utf-8")
            wrapper = object()
            with mock.patch("scripts.train_dispersion_physics.DispersionInverseDataset",
                            return_value=object()), mock.patch(
                    "scripts.train_dispersion_physics.CompatibleDispersionDataset",
                    return_value=wrapper):
                dataset, digest = load_supervision_dataset(
                    Path(directory), "compatible", path, "B", 7)
            self.assertIs(dataset, wrapper)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_set_supervision_aggregates_all_targets_and_selects_physics_clean(self):
        class Model:
            def training_loss(self, batch):
                value = batch["parameters"][:, 0].mean()
                return {"classification": value * 0 + 2,
                        "generation": value}, batch["parameters"]

        batch = {
            "parameters": torch.tensor([[3., 0., 0.]]),
            "oc_class": torch.tensor([0]),
            "compatible_parameters": torch.tensor([[[1., 0., 0.],
                                                        [3., 0., 0.]]]),
            "compatible_oc_class": torch.tensor([[0, 0]]),
            "compatible_weights": torch.tensor([[.25, .75]]),
            "physics_target_index": torch.tensor([1]),
        }
        terms, clean = posterior_supervision_terms(Model(), batch)
        self.assertAlmostEqual(float(terms["classification"]), 2.0)
        self.assertAlmostEqual(float(terms["generation"]), 2.5)
        self.assertTrue(torch.equal(clean, torch.tensor([[3., 0., 0.]])))

    def test_single_and_compatible_have_identical_update_schedule(self):
        schedules = []
        for targets in (["single"] * 5, [f"target-{i}" for i in range(5)]):
            calls = []
            with mock.patch("scripts.train_dispersion_physics.torch.randint",
                            return_value=torch.tensor([0])), mock.patch(
                    "scripts.train_dispersion_physics.default_collate",
                    side_effect=lambda rows: rows[0]), mock.patch(
                    "scripts.train_dispersion_physics._to_device",
                    side_effect=lambda batch, device: batch), mock.patch(
                    "scripts.train_dispersion_physics.physics_update",
                    side_effect=lambda model, optimizer, batch, config:
                    calls.append((batch["target_run_id"], config is not None)) or {"total": 1.}):
                rows = list(physical_updates(
                    object(), object(), _Dataset(list(targets)), base_step=100,
                    step=100, target_step=105, physics_every=2,
                    config=object(), device="cpu"))
            self.assertEqual(len(calls), 5)
            schedules.append([row[1] for row in rows])
        self.assertEqual(schedules[0], schedules[1])
        self.assertEqual(schedules[0], [False, True, False, True, False])

    def test_checkpoint_restores_supervision_rng_exactly_and_rejects_mode_change(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        generator = torch.Generator().manual_seed(19)
        for _ in range(3):
            torch.randint(100, (1,), generator=generator)
        state = generator.get_state()
        expected = [int(torch.randint(100, (1,), generator=generator)) for _ in range(5)]
        metadata = {"supervision": "compatible",
                    "compatible_labels_sha256": "a" * 64}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, step=3,
                            supervision_rng_state=state)
            restored = torch.Generator()
            load_checkpoint(path, model, optimizer, metadata,
                            supervision_rng_setter=restored.set_state)
            actual = [int(torch.randint(100, (1,), generator=restored)) for _ in range(5)]
            self.assertEqual(actual, expected)
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                load_checkpoint(path, model, optimizer,
                                {**metadata, "supervision": "single"})

    def test_checkpoint_rejects_unsupported_pickle_object(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        metadata = {"supervision": "single",
                    "compatible_labels_sha256": None}
        with tempfile.TemporaryDirectory() as directory:
            normal = Path(directory) / "normal.pt"
            torch.save({"metadata": metadata, "tensor": torch.ones(1),
                        "primitive": [1, "safe", None]}, normal)
            loaded = load_checkpoint_payload(normal)
            self.assertEqual(loaded["metadata"], metadata)
            self.assertTrue(torch.equal(loaded["tensor"], torch.ones(1)))

            path = Path(directory) / "unsupported.pt"
            torch.save({"metadata": metadata, "unsupported":
                        _UnsupportedCheckpointValue()}, path)
            with self.assertRaises(pickle.UnpicklingError):
                load_checkpoint_payload(path)
            with self.assertRaises(pickle.UnpicklingError):
                load_checkpoint(path, model, optimizer, metadata)

    def test_resume_matches_uninterrupted_global_and_supervision_rng_trace(self):
        def trace(dataset, model, optimizer, *, step, target_step):
            with mock.patch("scripts.train_dispersion_physics.physics_update",
                            return_value={"total": 1.0}):
                rows = list(physical_updates(
                    model, optimizer, dataset, base_step=0, step=step,
                    target_step=target_step, physics_every=2,
                    config=object(), device="cpu"))
            self.assertTrue(all(torch.isfinite(torch.tensor(row[2]["total"]))
                                for row in rows))
            return [row[3] for row in rows]

        uninterrupted_model = torch.nn.Linear(1, 1)
        uninterrupted_optimizer = torch.optim.Adam(uninterrupted_model.parameters())
        torch.manual_seed(101)
        uninterrupted = trace(_StatefulDataset(202), uninterrupted_model,
                              uninterrupted_optimizer, step=0, target_step=8)

        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        dataset = _StatefulDataset(202)
        torch.manual_seed(101)
        first = trace(dataset, model, optimizer, step=0, target_step=3)
        metadata = {"supervision": "compatible",
                    "compatible_labels_sha256": "b" * 64}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            save_checkpoint(
                path, model, optimizer, metadata, step=3,
                supervision_rng_state=dataset.get_supervision_rng_state())
            resumed_model = torch.nn.Linear(1, 1)
            resumed_optimizer = torch.optim.Adam(resumed_model.parameters())
            resumed_dataset = _StatefulDataset(999)
            step = load_checkpoint(
                path, resumed_model, resumed_optimizer, metadata,
                supervision_rng_setter=resumed_dataset.set_supervision_rng_state)
            resumed = trace(resumed_dataset, resumed_model, resumed_optimizer,
                            step=step, target_step=8)
        self.assertEqual(first + resumed, uninterrupted)


if __name__ == "__main__":
    unittest.main()
