import unittest
from unittest.mock import patch
import torch

from laser_inv.simulator.dispersion_laser import (
    DispersionLaserConfig,
    simulate_dispersion_laser,
    simulate_dispersion_laser_oc_batch,
)


def tiny_config():
    return DispersionLaserConfig(
        samples=128,
        time_window_ps=256.0,
        dz_m=2.0,
        max_round_trips=2,
        min_round_trips=2,
        check_every=1,
        stable_checks=1,
        shape_tolerance=1.0,
        energy_cv_tolerance=1.0,
        average_round_trips=2,
    )


class DispersionLaserForwardTests(unittest.TestCase):
    def test_new_rules_accept_hard_diagnostic_without_old_protocol_gate(self):
        fake = {
            "repetition_Hz": torch.tensor(7.705e6),
            "statistical_steady_state_verified": True,
            "diagnostics": {"label": 1, "failure_reasons": []},
            "diagnostic_horizon_valid": False,
        }
        with patch("laser_inv.simulator.laser_s_torch.simulate_laser_s", return_value=fake):
            result = simulate_dispersion_laser(
                torch.tensor([15.0, 11.5, 35.0], dtype=torch.float64),
                output_fraction=0.10, config=tiny_config(), seed=7, device="cpu")
        self.assertEqual(result["stable_single_pulse"], 1)

    def test_nonfinite_physical_run_remains_a_completed_negative(self):
        fake = {
            "round_trips": 2,
            "curves_available": False,
            "statistical_steady_state_verified": False,
            "diagnostics": {"label": 0, "failure_reasons": ["nonfinite"]},
        }
        with patch("laser_inv.simulator.laser_s_torch.simulate_laser_s", return_value=fake):
            result = simulate_dispersion_laser(
                torch.tensor([15.0, 11.5, 35.0], dtype=torch.float64),
                output_fraction=0.10, config=tiny_config(), seed=7, device="cpu")
        self.assertEqual(result["stable_single_pulse"], 0)
        self.assertFalse(result["curves_available"])

    def test_reference_forward_is_finite_and_has_expected_repetition_rate(self):
        result = simulate_dispersion_laser(
            torch.tensor([15.0, 11.5, 35.0], dtype=torch.float64),
            output_fraction=0.10,
            config=tiny_config(),
            seed=7,
            device="cpu",
        )

        self.assertAlmostEqual(result["repetition_MHz"], 7.705, delta=0.07705)
        self.assertTrue(torch.isfinite(result["time_power_W"]).all())
        self.assertTrue(torch.isfinite(result["spectrum_fft_raw"]).all())
        self.assertEqual(result["averaging_window"], 2)

    def test_same_seed_repeats_the_same_bounded_forward(self):
        parameters = torch.tensor([15.0, 11.5, 35.0], dtype=torch.float64)
        first = simulate_dispersion_laser(
            parameters, output_fraction=0.10, config=tiny_config(), seed=1701, device="cpu")
        second = simulate_dispersion_laser(
            parameters, output_fraction=0.10, config=tiny_config(), seed=1701, device="cpu")

        torch.testing.assert_close(first["time_power_W"], second["time_power_W"], rtol=0, atol=0)
        torch.testing.assert_close(first["spectrum_fft_raw"], second["spectrum_fft_raw"], rtol=0, atol=0)

    def test_output_coupling_batch_matches_scalar_runs_with_common_noise(self):
        parameters = torch.tensor([15.0, 11.5, 35.0], dtype=torch.float64)
        fractions = (0.05, 0.10, 0.40)
        batched = simulate_dispersion_laser_oc_batch(
            parameters, output_fractions=fractions, config=tiny_config(),
            seed=1701, device="cpu")
        scalar = [simulate_dispersion_laser(
            parameters, output_fraction=fraction, config=tiny_config(),
            seed=1701, device="cpu") for fraction in fractions]

        self.assertEqual(len(batched), len(scalar))
        for actual, expected in zip(batched, scalar):
            for key in ("time_power_W", "spectrum_fft_raw", "final_field"):
                torch.testing.assert_close(actual[key], expected[key], rtol=1e-12, atol=1e-12)
            for key in ("round_trips", "stable_single_pulse", "noise_draws_consumed"):
                self.assertEqual(actual[key], expected[key])
            self.assertAlmostEqual(actual["repetition_MHz"], expected["repetition_MHz"], places=12)


if __name__ == "__main__":
    unittest.main()
