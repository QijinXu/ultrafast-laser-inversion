"""Stable-positive inverse records from the frozen 1017 formal batch."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from laser_inv.data.raw_store import _file_sha256
from laser_inv.physics.measurement_operators import osa_observation


class SecondDatasetInverseDataset(Dataset):
    def __init__(self, root, split):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("protocol") != "second-dataset-formal-batch-v1":
            raise ValueError("unexpected second-dataset protocol")
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test")
        self.rows = []
        self._cache = {}
        for expected in self.manifest["cases"]:
            if expected["split"] != split:
                continue
            case_dir = self.root / "cases" / expected["case_id"]
            record_path = case_dir / "record.json"
            if not record_path.is_file():
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record.get("status") != "completed" or record.get("label") != 1:
                continue
            for key in ("case_id", "configuration_id", "split", "edf_m", "smf_m",
                        "pump_mW", "output_fraction"):
                if record.get(key) != expected.get(key):
                    raise ValueError(f"record/manifest mismatch for {expected['case_id']}: {key}")
            payload = case_dir / "curves.npz"
            if not payload.is_file() or _file_sha256(payload) != record.get("curves_sha256"):
                raise ValueError(f"positive payload hash mismatch {expected['case_id']}")
            self.rows.append((record, payload))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if index in self._cache:
            return self._cache[index]
        record, payload = self.rows[index]
        with np.load(payload, allow_pickle=False) as arrays:
            time_axis = torch.as_tensor(np.asarray(arrays["time_ps"], dtype=np.float32) * 1e-12)
            acf = torch.as_tensor(np.asarray(arrays["acf_average"], dtype=np.float32))
            wavelength = torch.as_tensor(np.asarray(arrays["wavelength_nm"], dtype=np.float32))
            spectrum = torch.as_tensor(np.asarray(arrays["spectrum_W_per_nm"], dtype=np.float32))
        if (time_axis.ndim != 1 or time_axis.shape != acf.shape
                or wavelength.ndim != 1 or wavelength.shape != spectrum.shape
                or not all(torch.isfinite(value).all() for value in
                           (time_axis, acf, wavelength, spectrum))
                or (acf < 0).any() or (spectrum < 0).any()):
            raise ValueError(f"invalid measurement curves in {payload}")
        acf = acf / acf.max().clamp_min(torch.finfo(acf.dtype).tiny)
        osa_support = (wavelength >= 1545.0) & (wavelength <= 1585.0)
        if int(osa_support.sum()) < 2:
            raise ValueError(f"spectrum does not cover the frozen OSA range in {payload}")
        osa_axis, osa_linear, _ = osa_observation(
            wavelength[osa_support], spectrum[osa_support])
        oc_categories = self.manifest["oc_categories"]
        try:
            oc_class = next(i for i, value in enumerate(oc_categories)
                            if abs(float(value) - float(record["output_fraction"])) < 1e-9)
        except StopIteration as error:
            raise ValueError(f"unknown OC fraction in {payload}") from error
        item = {
            "time": (time_axis, acf, torch.ones_like(time_axis, dtype=torch.bool)),
            "spectrum": (osa_axis * 1e-9, osa_linear,
                         torch.ones_like(osa_axis, dtype=torch.bool)),
            "parameters": torch.tensor(
                [record["edf_m"], record["smf_m"], record["pump_mW"]],
                dtype=torch.float32),
            "oc_class": oc_class,
            "case_id": record["case_id"],
            "configuration_id": record["configuration_id"],
            "payload_sha256": record["curves_sha256"],
        }
        self._cache[index] = item
        return item
