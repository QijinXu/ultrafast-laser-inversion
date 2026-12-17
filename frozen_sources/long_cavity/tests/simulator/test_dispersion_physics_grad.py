import unittest

import torch

from laser_inv.simulator.dispersion_laser import differentiable_dispersion_physics
from laser_inv.simulator.laser_s_torch import LaserSConfig, simulate_laser_s


class DispersionPhysicsGradientTests(unittest.TestCase):
    def test_pump_and_edf_keep_gain_gradient(self):
        parameters = torch.tensor([15.0, 11.5, 35.0], requires_grad=True)
        physics = differentiable_dispersion_physics(parameters, output_fraction=0.10)
        gradient, = torch.autograd.grad(physics.gain_db_m, parameters)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertNotEqual(float(gradient[0]), 0.0)
        self.assertNotEqual(float(gradient[2]), 0.0)

    def test_short_fixed_tail_backpropagates_to_all_continuous_parameters(self):
        parameters = torch.tensor([15.0, 11.5, 35.0], requires_grad=True)
        physics = differentiable_dispersion_physics(parameters, output_fraction=0.10)
        result = simulate_laser_s(
            parameters[:2],
            LaserSConfig(samples=32, time_window_ps=32.0, dz_m=20.0,
                         round_trips=2, average_round_trips=2, seed=9),
            physics,
        )
        loss = result["time_power_W"].mean() + result["spectrum_W_per_nm"].mean()
        gradient, = torch.autograd.grad(loss, parameters)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue((gradient != 0).all())


if __name__ == "__main__":
    unittest.main()
