import unittest
from unittest import mock

import torch

from laser_inv.physics.measurement_operators import (
    gaussian_intensity_autocorrelation,
    osa_observation,
)
from laser_inv.simulator.dispersion_laser import differentiable_dispersion_physics
from laser_inv.simulator.laser_s_torch import LaserSConfig, simulate_laser_s
from laser_inv.model.dispersion_posterior import DispersionPosterior
from laser_inv.training.dispersion_physics import (
    fixed_tail_physics_terms,
    joint_physics_terms,
)
from scripts.train_dispersion_physics import physics_update, tail_config, uses_physics


class DispersionPhysicsTrainingTests(unittest.TestCase):
    def test_joint_terms_use_target_warm_start_but_original_measurements(self):
        model = mock.Mock()
        model.training_loss.return_value = ({"classification": torch.tensor(1.),
                                             "generation": torch.tensor(2.)},
                                            torch.tensor([[15., 11.5, 35.]]))
        observation_physics = {
            "final_field": torch.tensor([[1.]]),
            "final_rng_state": torch.tensor([[2]], dtype=torch.uint8),
        }
        warm_start = {
            "final_field": torch.tensor([[3.]]),
            "final_rng_state": torch.tensor([[4]], dtype=torch.uint8),
        }
        batch = {
            "oc_class": torch.tensor([0]),
            "physics": observation_physics,
            "warm_start": warm_start,
            "time": (torch.tensor([[5.]]), torch.tensor([[6.]]),
                     torch.tensor([[True]])),
            "spectrum": (torch.tensor([[7.]]), torch.tensor([[8.]]),
                         torch.tensor([[True]])),
        }
        with mock.patch(
                "laser_inv.training.dispersion_physics.fixed_tail_physics_terms",
                return_value=({"curve": torch.tensor(0.), "i0": torch.tensor(0.),
                               "width": torch.tensor(0.)}, object())) as fixed:
            joint_physics_terms(model, batch, object())
        call = fixed.call_args
        self.assertIs(call.args[2], batch)
        self.assertTrue(torch.equal(call.kwargs["initial_field"],
                                    warm_start["final_field"][0]))
        self.assertTrue(torch.equal(call.kwargs["initial_rng_state"],
                                    warm_start["final_rng_state"][0]))

    def test_equal_round_budget_schedules(self):
        schedules = ((100, 100), (10, 10), (1, 1))
        for every, rounds in schedules:
            budget = sum(rounds for step in range(1, 101)
                         if uses_physics(step, every))
            self.assertEqual(budget, 100)

    def test_tail_configuration_averages_exact_propagated_rounds(self):
        for rounds in (1, 10, 100):
            config = tail_config(rounds)
            self.assertEqual(config.round_trips, rounds)
            self.assertEqual(config.average_round_trips, rounds)

    def test_measurement_and_absolute_losses_backpropagate_to_three_parameters(self):
        config = LaserSConfig(samples=128, time_window_ps=8.0, dz_m=20.0,
                              round_trips=2, average_round_trips=2, seed=13,
                              ase_enabled=False)
        target = torch.tensor([15.0, 11.5, 35.0])
        with torch.no_grad():
            observed = simulate_laser_s(
                target[:2], config,
                differentiable_dispersion_physics(target, output_fraction=.10))
            ac_x, ac_y = gaussian_intensity_autocorrelation(
                observed["time_ps"], observed["time_power_W"])
            osa_x, osa_y, _ = osa_observation(
                observed["wavelength_nm"], observed["spectrum_W_per_nm"])
        batch = {
            "time": (ac_x[None] * 1e-12, ac_y[None], torch.ones_like(ac_y[None], dtype=torch.bool)),
            "spectrum": (osa_x[None] * 1e-9, osa_y[None], torch.ones_like(osa_y[None], dtype=torch.bool)),
            "physics": {name: value[None] for name, value in {
                "time_ps": observed["time_ps"], "time_power_W": observed["time_power_W"],
                "wavelength_nm": observed["wavelength_nm"],
                "spectrum_W_per_nm": observed["spectrum_W_per_nm"],
                "final_field": observed["final_field"],
                "final_rng_state": observed["final_rng_state"]}.items()},
            "parameters": target[None],
            "oc_class": torch.tensor([1]),
        }
        predicted = torch.tensor([15.1, 11.4, 36.0], requires_grad=True)
        terms, _ = fixed_tail_physics_terms(
            predicted, .10, batch, 0, config,
            initial_field=observed["final_field"],
            initial_rng_state=observed["final_rng_state"])
        loss = terms["curve"] + 4 * terms["i0"] + terms["width"]
        gradient, = torch.autograd.grad(loss, predicted)
        self.assertTrue(torch.isfinite(torch.stack(tuple(terms.values()))).all())
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue((gradient != 0).all())

        model = DispersionPosterior("rf")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        report = physics_update(model, optimizer, batch, config)
        self.assertTrue(torch.isfinite(torch.tensor(list(report.values()))).all())

        model = DispersionPosterior("rf")
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        report = physics_update(model, optimizer, batch, None)
        self.assertEqual(set(report), {"classification", "generation", "total"})
        self.assertTrue(torch.isfinite(torch.tensor(list(report.values()))).all())


if __name__ == "__main__":
    unittest.main()
