import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from laser_inv.data.dispersion_inverse import DispersionInverseDataset


class DispersionInverseDatasetTests(unittest.TestCase):
    def test_only_stable_positive_is_loaded_with_measurement_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "records").mkdir()
            (root / "raw").mkdir()
            rows = []
            for index, label in enumerate((1, 0)):
                configuration_id = f"config-{index}"
                rows.append({"configuration_id": configuration_id, "split": "train",
                             "edf_length_m": 15.0, "smf_length_m": 11.5,
                             "pump_mW": 35.0, "oc_class": index,
                             "output_fraction": (index + 1) * 0.05})
                npz = root / "raw" / f"{configuration_id}-23001.npz"
                np.savez(npz, ac_delay_ps=np.array([-1., 0., 1.]),
                         autocorrelation=np.array([0.2, 1., 0.2]),
                         osa_wavelength_nm=np.array([1565.36, 1565.4, 1565.44]),
                         osa_linear_relative=np.array([0.4, 1., 0.4]),
                         time_ps=np.array([-1., 0., 1.]),
                         time_power_W=np.array([0.1, 0.5, 0.1]),
                         wavelength_nm=np.array([1565.36, 1565.4, 1565.44]),
                         spectrum_W_per_nm=np.array([0.2, 0.7, 0.2]),
                         final_field=np.ones(3, dtype=np.complex64),
                         final_rng_state=np.arange(4, dtype=np.uint8))
                (root / "records" / f"{configuration_id}-23001.json").write_text(json.dumps({
                    **rows[-1], "seed": 23001, "status": "completed",
                    "stable_single_pulse": label, "curves_available": True,
                    "source_commit": "source", "data_protocol_version": "protocol",
                    "measurement_version": "measurement",
                    "relative_npz": npz.relative_to(root).as_posix(),
                    "file_sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}), encoding="utf-8")
            (root / "design.json").write_text(json.dumps({
                "metadata": {"source_commit": "source", "data_protocol_version": "protocol",
                             "measurement_version": "measurement"},
                "configurations": rows,
                "runs": [{"run_id": f"config-{index}-23001", "configuration_id": f"config-{index}",
                          "seed": 23001} for index in range(2)]}), encoding="utf-8")
            dataset = DispersionInverseDataset(root, "train", include_physics=True)
            self.assertEqual(len(dataset), 1)
            item = dataset[0]
            self.assertEqual(item["run_id"], "config-0-23001")
            self.assertEqual(item["configuration_id"], "config-0")
            self.assertEqual(item["payload_sha256"], hashlib.sha256((root / "raw/config-0-23001.npz").read_bytes()).hexdigest())
            self.assertEqual(item["oc_class"], 0)
            self.assertEqual(item["parameters"].tolist(), [15.0, 11.5, 35.0])
            self.assertAlmostEqual(item["time"][0][0].item(), -1e-12, places=18)
            self.assertAlmostEqual(item["spectrum"][0][1].item(), 1565.4e-9, places=13)
            np.testing.assert_allclose(item["time"][1].numpy(), [0.2, 1.0, 0.2], rtol=1e-6)
            physics = item["physics"]
            self.assertEqual(physics["final_field"].dtype, torch.complex64)
            self.assertEqual(physics["final_rng_state"].dtype, torch.uint8)
            np.testing.assert_allclose(physics["time_power_W"].numpy(), [0.1, 0.5, 0.1])

    def test_corrupt_positive_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "records").mkdir()
            (root / "raw").mkdir()
            npz = root / "raw" / "a-1.npz"
            np.savez(npz, ac_delay_ps=np.array([0.]), autocorrelation=np.array([1.]),
                     osa_wavelength_nm=np.array([1565.4]), osa_linear_relative=np.array([1.]))
            (root / "records/a-1.json").write_text(json.dumps({
                "configuration_id": "a", "seed": 1, "status": "completed",
                "stable_single_pulse": 1, "curves_available": True,
                "source_commit": "source", "data_protocol_version": "protocol",
                "measurement_version": "measurement", "relative_npz": "raw/a-1.npz",
                "file_sha256": "wrong"}), encoding="utf-8")
            (root / "design.json").write_text(json.dumps({
                "metadata": {"source_commit": "source", "data_protocol_version": "protocol",
                             "measurement_version": "measurement"},
                "configurations": [{"configuration_id": "a", "split": "train", "oc_class": 0,
                                    "edf_length_m": 15.0, "smf_length_m": 11.5,
                                    "pump_mW": 35.0, "output_fraction": 0.05}],
                "runs": [{"run_id": "a-1", "configuration_id": "a", "seed": 1}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash"):
                DispersionInverseDataset(root, "train")


if __name__ == "__main__":
    unittest.main()
