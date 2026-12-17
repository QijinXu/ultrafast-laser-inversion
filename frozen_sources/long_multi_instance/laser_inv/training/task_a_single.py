"""Minimal single-supervision training utilities for Task A raw records."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from laser_inv.model.ilr4m import ilr_to_lengths
from laser_inv.physics import laser_observable_losses
from laser_inv.simulator import simulate_four_lengths_torch


LEGACY_RAW_PROTOCOL = "task_a_4m_raw_v1"
CURRENT_RAW_PROTOCOL = "task_a_4m_raw_v2"
LEGACY_SPECTRAL_TRANSFORM = "legacy_fft_squared_div_n2"
CURRENT_SPECTRAL_TRANSFORM = "none_fft_bin_power_w"


def deterministic_split(sample_ids):
    """Return an order-independent deterministic 80/10/10 temporary split."""
    rows = list(sample_ids)
    ordered = sorted(set(rows), key=lambda value: hashlib.sha256(value.encode()).digest())
    if len(ordered) != len(rows):
        raise ValueError("sample IDs must be unique")
    train_end = len(ordered) * 8 // 10
    validation_end = len(ordered) * 9 // 10
    return {"train": ordered[:train_end], "validation": ordered[train_end:validation_end],
            "test": ordered[validation_end:]}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_records(root):
    """Verify completed chunk manifests and return sample-id to raw-file paths."""
    root = Path(root)
    records, simulator_hash = {}, None
    for manifest_path in sorted(root.glob("chunk_*.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed" or manifest["counts"].get("failed"):
            raise ValueError(f"chunk is not cleanly completed: {manifest_path.name}")
        if simulator_hash not in (None, manifest["simulator_hash"]):
            raise ValueError("chunks use different simulator hashes")
        simulator_hash = manifest["simulator_hash"]
        for record in manifest["records"]:
            sample_id = record["sample_id"]
            path = root / record["relative_path"]
            if sample_id in records or not path.is_file() or _sha256(path) != record["file_sha256"]:
                raise ValueError(f"invalid or duplicate raw record: {sample_id}")
            records[sample_id] = path
    if not records:
        raise ValueError("no completed raw records found")
    return records, simulator_hash


class RawTaskADataset(Dataset):
    def __init__(self, records, sample_ids):
        self.records = records
        self.sample_ids = list(sample_ids)
        if not self.sample_ids:
            raise ValueError("sample_ids must not be empty")
        _, self.spectral_transform = load_task_a_arrays(
            self.records[self.sample_ids[0]],
        )

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        arrays, transform = load_task_a_arrays(self.records[self.sample_ids[index]])
        if transform != self.spectral_transform:
            raise ValueError("dataset mixes incompatible spectral representations")
        return {name: torch.from_numpy(np.array(value, dtype=np.float32, copy=True))
                for name, value in arrays.items()}


def load_task_a_arrays(path):
    """Load one record and derive v2 FFT-bin power without rewriting v1 bytes."""
    with np.load(path, allow_pickle=False) as raw:
        protocol = str(raw["protocol"].item())
        arrays = {name: np.array(raw[name], copy=True)
                  for name in ("time_axis_s", "time_intensity", "wavelength_axis_m",
                               "spectrum_power", "lengths_m")}
    if protocol == LEGACY_RAW_PROTOCOL:
        arrays["spectrum_power"] /= arrays["spectrum_power"].size**2
        transform = LEGACY_SPECTRAL_TRANSFORM
    elif protocol == CURRENT_RAW_PROTOCOL:
        transform = CURRENT_SPECTRAL_TRANSFORM
    else:
        raise ValueError(f"unsupported raw protocol: {protocol}")
    return arrays, transform


def _condition(batch, encoder):
    time_mask = torch.ones_like(batch["time_axis_s"], dtype=torch.bool)
    spectrum_mask = torch.ones_like(batch["wavelength_axis_m"], dtype=torch.bool)
    return encoder(
        time=(batch["time_axis_s"], batch["time_intensity"], time_mask),
        spectrum=(batch["wavelength_axis_m"], batch["spectrum_power"], spectrum_mask),
    )


def physics_components(batch, predicted_ilr, simulator_config, power_floors=(1e-12, 1e-12)):
    if predicted_ilr.shape[0] != 1:
        raise ValueError("differentiable SSFM training requires batch size one")
    lengths = ilr_to_lengths(predicted_ilr)[0]
    observation = (simulator_config(lengths) if isinstance(simulator_config, torch.nn.Module)
                   else simulate_four_lengths_torch(lengths, simulator_config))
    physical = laser_observable_losses(
        batch["time_axis_s"][0], observation.time_power_w, batch["time_intensity"][0],
        batch["wavelength_axis_m"][0], observation.spectrum_bin_power_w,
        batch["spectrum_power"][0],
        power_floors=power_floors,
    )
    return {
        "curve": physical["time_curve"] + physical["spectrum_curve"],
        "i0": physical["i0_time"] + physical["i0_spectrum"],
        "width": physical["width"],
        "sech": physical["sech_time"] + physical["sech_spectrum"],
    }


def training_components(batch, encoder, posterior, *, simulator_config=None):
    diffusion, predicted_ilr = posterior.training_terms(
        batch["lengths_m"], _condition(batch, encoder),
    )
    components = {"diffusion": diffusion}
    if simulator_config is not None:
        components.update(physics_components(batch, predicted_ilr, simulator_config))
    return components


def train_batch(batch, encoder, posterior, optimizer, *, simulator_config=None,
                return_components=False):
    optimizer.zero_grad(set_to_none=True)
    components = training_components(
        batch, encoder, posterior, simulator_config=simulator_config,
    )
    loss = (components["diffusion"] + components.get("curve", 0)
            + 4 * components.get("i0", 0) + components.get("width", 0)
            + .5 * components.get("sech", 0))
    components["total"] = loss
    if not torch.isfinite(loss):
        raise FloatingPointError("training loss is not finite")
    loss.backward()
    optimizer.step()
    if return_components:
        return {name: float(value.detach()) for name, value in components.items()}
    return float(loss.detach())
