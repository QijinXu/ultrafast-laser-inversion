from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from laser_inv.data.dispersion_store import (
    BATCH_DATA_PROTOCOL_VERSION,
    generate_dispersion_oc_group,
    generate_dispersion_run,
)
from laser_inv.simulator.dispersion_laser import DispersionLaserConfig


class DispersionStoreTests(unittest.TestCase):
    @staticmethod
    def _configuration(identifier, oc_class, fraction):
        return {
            "configuration_id": identifier,
            "continuous_point_id": "point-00",
            "split": "train",
            "is_anchor": False,
            "edf_length_m": 15.0,
            "smf_length_m": 11.5,
            "pump_mW": 35.0,
            "oc_class": oc_class,
            "output_fraction": fraction,
        }

    def test_completed_physical_failure_has_no_curve_file(self):
        configuration = {
            "configuration_id": "physical-failure", "split": "train",
            "edf_length_m": 15.0, "smf_length_m": 11.5,
            "pump_mW": 35.0, "oc_class": 1, "output_fraction": 0.10,
        }
        fake = {
            "round_trips": 2, "curves_available": False,
            "statistical_steady_state_verified": False,
            "stable_single_pulse": 0,
            "diagnostics": {"label": 0, "failure_reasons": ["nonfinite"]},
            "repetition_MHz": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            with patch("laser_inv.data.dispersion_store.simulate_dispersion_laser", return_value=fake):
                record = generate_dispersion_run(
                    configuration, 1701, directory,
                    config=DispersionLaserConfig(samples=128),
                    source_commit="test-source", device="cpu")
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["stable_single_pulse"], 0)
            self.assertIsNone(record["relative_npz"])

    def test_completed_run_contains_ideal_and_measurement_domains_and_resumes(self):
        configuration = {
            "configuration_id": "reference",
            "continuous_point_id": "anchor-00",
            "split": "test",
            "is_anchor": True,
            "edf_length_m": 15.0,
            "smf_length_m": 11.5,
            "pump_mW": 35.0,
            "oc_class": 1,
            "output_fraction": 0.10,
        }
        config = DispersionLaserConfig(
            samples=128, dz_m=2.0, max_round_trips=2, min_round_trips=2,
            check_every=1, stable_checks=1, shape_tolerance=1.0,
            energy_cv_tolerance=1.0, average_round_trips=2)
        with tempfile.TemporaryDirectory() as directory:
            first = generate_dispersion_run(
                configuration, 1701, directory, config=config,
                source_commit="test-source", device="cpu")
            arrays = np.load(Path(directory) / first["relative_npz"])
            required = {
                "time_ps", "time_power_W", "wavelength_nm", "spectrum_W_per_nm",
                "ac_delay_ps", "autocorrelation", "osa_wavelength_nm",
                "osa_linear_relative", "osa_relative_dB", "spectrum_fft_raw",
                "final_field", "final_rng_state",
            }
            self.assertLessEqual(required - set(arrays.files), set())
            second = generate_dispersion_run(
                configuration, 1701, directory, config=config,
                source_commit="test-source", device="cpu")
            self.assertEqual(second["status"], "verified_skip")
            self.assertEqual(first["file_sha256"], second["file_sha256"])

    def test_oc_batch_records_protocol_engine_hash_and_resumes_partial_group(self):
        first = self._configuration("oc-05", 0, 0.05)
        second = self._configuration("oc-10", 1, 0.10)
        config = DispersionLaserConfig(
            samples=128, dz_m=2.0, max_round_trips=2, min_round_trips=2,
            check_every=1, stable_checks=1, shape_tolerance=1.0,
            energy_cv_tolerance=1.0, average_round_trips=2)
        with tempfile.TemporaryDirectory() as directory:
            initial = generate_dispersion_oc_group(
                [first], 1701, directory, config=config,
                source_commit="batch-source", device="cpu")
            completed = Path(directory) / "records/oc-05-1701.json"
            original = completed.read_bytes()
            resumed = generate_dispersion_oc_group(
                [first, second], 1701, directory, config=config,
                source_commit="batch-source", device="cpu")
            record = __import__("json").loads(completed.read_text(encoding="utf-8"))
            after = completed.read_bytes()

        self.assertEqual(initial[0]["status"], "completed")
        self.assertEqual(resumed[0]["status"], "verified_skip")
        self.assertEqual(resumed[1]["status"], "completed")
        self.assertEqual(after, original)
        self.assertEqual(record["data_protocol_version"], BATCH_DATA_PROTOCOL_VERSION)
        self.assertRegex(record["batch_engine_sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
