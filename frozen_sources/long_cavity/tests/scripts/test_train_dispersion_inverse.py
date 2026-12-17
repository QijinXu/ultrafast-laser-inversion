import tempfile
import unittest
from pathlib import Path

import torch

from laser_inv.model.dispersion_posterior import DispersionPosterior
from scripts.train_dispersion_inverse import (
    evaluate_validation,
    load_checkpoint,
    save_checkpoint,
    save_progress,
    train_updates,
)
from scripts.evaluate_dispersion_condition_shuffle import (
    condition_derangement,
    pair_targets_with_observations,
)


class TinyDataset:
    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {
            "time": (torch.linspace(-16e-12, 16e-12, 9),
                     torch.tensor([0., .05, .2, .6, 1., .6, .2, .05, 0.]),
                     torch.ones(9, dtype=torch.bool)),
            "spectrum": (torch.linspace(1550e-9, 1580e-9, 9),
                         torch.tensor([0., .05, .2, .6, 1., .6, .2, .05, 0.]),
                         torch.ones(9, dtype=torch.bool)),
            "parameters": torch.tensor([14.5 + index / 3, 11.0 + index / 3,
                                        35.0 + index * 10]),
            "oc_class": index,
        }


class TrainDispersionInverseTests(unittest.TestCase):
    def test_condition_shuffle_moves_only_observations(self):
        dataset = TinyDataset()
        order = condition_derangement(len(dataset), seed=17)
        self.assertTrue(all(index != order[index] for index in range(len(dataset))))
        batch = pair_targets_with_observations(dataset, [0, 1, 2], order)
        self.assertTrue(torch.equal(batch["parameters"][0], dataset[0]["parameters"]))
        self.assertEqual(int(batch["oc_class"][0]), dataset[0]["oc_class"])
        self.assertTrue(torch.equal(batch["time"][1][0], dataset[order[0]]["time"][1]))

    def test_one_update_checkpoint_and_protocol_rejection(self):
        model = DispersionPosterior("rf")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        losses = train_updates(model, TinyDataset(), optimizer, updates=1, batch_size=2,
                               device="cpu")
        self.assertEqual(len(losses), 1)
        self.assertTrue(torch.isfinite(torch.tensor(losses)).all())
        metadata = {"source_commit": "source", "data_protocol_version": "protocol",
                    "measurement_version": "measurement", "oc_fractions": list(range(8)),
                    "model_type": "rf"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, metadata, step=1)
            restored = DispersionPosterior("rf")
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
            self.assertEqual(load_checkpoint(path, restored, restored_optimizer, metadata), 1)
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_checkpoint(path, restored, restored_optimizer,
                                {**metadata, "data_protocol_version": "old"})

    def test_progress_keeps_ten_thousand_step_snapshots(self):
        model = DispersionPosterior("rf")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rf.pt"
            save_progress(path, model, optimizer, {}, step=10000, snapshot_every=10000)
            self.assertTrue(path.is_file())
            self.assertTrue((path.parent / "rf.step_010000.pt").is_file())
            save_progress(path, model, optimizer, {}, step=10200, snapshot_every=10000)
            self.assertFalse((path.parent / "rf.step_010200.pt").exists())

    def test_validation_reports_fixed_candidate_metrics(self):
        torch.manual_seed(7)
        metrics = evaluate_validation(
            DispersionPosterior("rf"), TinyDataset(), batch_size=2,
            device="cpu", num_samples=4, seed=11,
        )
        self.assertEqual(metrics["records"], 3)
        self.assertEqual(metrics["num_samples"], 4)
        self.assertGreaterEqual(metrics["oc_top1_accuracy"], 0.0)
        self.assertLessEqual(metrics["oc_top1_accuracy"], 1.0)
        self.assertGreaterEqual(metrics["correct_oc_candidate_rate"], 0.0)
        self.assertLessEqual(metrics["correct_oc_candidate_rate"], 1.0)
        self.assertTrue(torch.isfinite(torch.tensor(
            metrics["configuration_best_of_n_score"])))


if __name__ == "__main__":
    unittest.main()
