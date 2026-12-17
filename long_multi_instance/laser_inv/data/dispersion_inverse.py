"""Stable-positive measurement pairs from the frozen four-parameter dataset."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .raw_store import _file_sha256


class DispersionInverseDataset(Dataset):
    def __init__(self, root, split, *, include_physics=False):
        self.root = Path(root)
        self.split = split
        self.include_physics = include_physics
        design = json.loads((self.root / "design.json").read_text(encoding="utf-8"))
        configurations = {row["configuration_id"]: row for row in design["configurations"]}
        self.rows = []
        for run in design["runs"]:
            configuration = configurations[run["configuration_id"]]
            if configuration["split"] != split:
                continue
            record_path = self.root / "records" / f"{run['run_id']}.json"
            if not record_path.is_file():
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record["status"] != "completed" or record["stable_single_pulse"] != 1:
                continue
            if (record["configuration_id"] != run["configuration_id"]
                    or record["seed"] != run["seed"]
                    or record.get("curves_available") is not True
                    or any(record[key] != design["metadata"][key] for key in
                           ("source_commit", "data_protocol_version", "measurement_version"))):
                raise ValueError(f"invalid positive record {run['run_id']}")
            payload = (self.root / record["relative_npz"]).resolve()
            if self.root.resolve() not in payload.parents or not payload.is_file():
                raise ValueError(f"missing positive payload {run['run_id']}")
            if _file_sha256(payload) != record["file_sha256"]:
                raise ValueError(f"positive payload hash mismatch {run['run_id']}")
            self.rows.append((configuration, payload, run["run_id"], record))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        configuration, payload, run_id, record = self.rows[index]
        with np.load(payload, allow_pickle=False) as arrays:
            def domain(axis, values, scale):
                x = torch.as_tensor(np.asarray(arrays[axis], dtype=np.float32) * scale)
                y = torch.as_tensor(np.asarray(arrays[values], dtype=np.float32))
                if (x.ndim != 1 or x.shape != y.shape or not torch.isfinite(x).all()
                        or not torch.isfinite(y).all() or (y < 0).any()):
                    raise ValueError(f"invalid measurement curve in {payload}")
                return x, y, torch.ones_like(x, dtype=torch.bool)

            item = {
                "time": domain("ac_delay_ps", "autocorrelation", 1e-12),
                "spectrum": domain("osa_wavelength_nm", "osa_linear_relative", 1e-9),
                "parameters": torch.tensor([configuration[key] for key in
                                            ("edf_length_m", "smf_length_m", "pump_mW")],
                                           dtype=torch.float32),
                "oc_class": configuration["oc_class"],
            }
            item.update({
                "run_id": run_id,
                "configuration_id": configuration["configuration_id"],
                "payload_sha256": record["file_sha256"],
            })
            if self.include_physics:
                names = ("time_ps", "time_power_W", "wavelength_nm",
                         "spectrum_W_per_nm", "final_field", "final_rng_state")
                if any(name not in arrays for name in names):
                    raise ValueError(f"missing physics state in {payload}")
                physics = {
                    "time_ps": torch.as_tensor(np.asarray(arrays["time_ps"], dtype=np.float32)),
                    "time_power_W": torch.as_tensor(np.asarray(arrays["time_power_W"], dtype=np.float32)),
                    "wavelength_nm": torch.as_tensor(np.asarray(arrays["wavelength_nm"], dtype=np.float32)),
                    "spectrum_W_per_nm": torch.as_tensor(np.asarray(arrays["spectrum_W_per_nm"], dtype=np.float32)),
                    "final_field": torch.as_tensor(np.asarray(arrays["final_field"], dtype=np.complex64)),
                    "final_rng_state": torch.as_tensor(np.asarray(arrays["final_rng_state"], dtype=np.uint8)),
                }
                if any(not torch.isfinite(value).all() for name, value in physics.items()
                       if name != "final_rng_state"):
                    raise ValueError(f"nonfinite physics state in {payload}")
                item["physics"] = physics
            return item
