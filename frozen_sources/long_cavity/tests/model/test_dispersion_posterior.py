import unittest

import torch

from laser_inv.model.dispersion_posterior import DispersionPosterior


class DispersionPosteriorTests(unittest.TestCase):
    def test_edm_and_flow_generate_bounded_four_parameter_candidates(self):
        batch = {
            "time": (torch.linspace(-32e-12, 32e-12, 33).repeat(2, 1),
                     torch.rand(2, 33), torch.ones(2, 33, dtype=torch.bool)),
            "spectrum": (torch.linspace(1550e-9, 1580e-9, 31).repeat(2, 1),
                         torch.rand(2, 31), torch.ones(2, 31, dtype=torch.bool)),
            "parameters": torch.tensor([[15.0, 11.5, 35.0], [14.5, 12.0, 60.0]]),
            "oc_class": torch.tensor([1, 6], dtype=torch.long),
        }
        for model_type in ("edm", "rf"):
            with self.subTest(model_type=model_type):
                model = DispersionPosterior(model_type)
                losses, clean = model.training_loss(batch)
                self.assertEqual(clean.shape, (2, 3))
                total = losses["classification"] + losses["generation"]
                self.assertTrue(torch.isfinite(total))
                total.backward()
                self.assertTrue(all(parameter.grad is not None and
                                    torch.isfinite(parameter.grad).all()
                                    for parameter in model.parameters() if parameter.requires_grad))
                with torch.no_grad():
                    result = model.sample(batch, num_samples=50)
                self.assertEqual(result["parameters"].shape, (2, 50, 3))
                self.assertEqual(result["oc_class"].shape, (2, 50))
                self.assertTrue(((result["oc_class"] >= 0) & (result["oc_class"] < 8)).all())
                self.assertTrue(((result["parameters"] >= torch.tensor([14., 10.5, 25.])) &
                                 (result["parameters"] <= torch.tensor([16., 12.5, 95.]))).all())


if __name__ == "__main__":
    unittest.main()
