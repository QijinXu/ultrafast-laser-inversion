"""Small coordinate-aware encoder for raw temporal and spectral curves."""

import torch
from torch import nn


class DualDomainEncoder(nn.Module):
    """Encode each physical domain independently, then fuse their pooled features."""

    _MODES = {"dual", "time_only", "spectrum_only", "no_coordinates"}

    def __init__(self, condition_dim=128, hidden_dim=128, mode="dual", spectrum_origin_m=1550e-9):
        super().__init__()
        if mode not in self._MODES:
            raise ValueError(f"mode must be one of {sorted(self._MODES)}")
        self.mode = mode
        self.spectrum_origin_m = spectrum_origin_m
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            for name in ("time", "spectrum")
        })
        domains = 1 if mode in {"time_only", "spectrum_only"} else 2
        self.fuse = nn.Sequential(nn.Linear(domains * hidden_dim, condition_dim), nn.SiLU())

    def _encode(self, name, raw):
        if raw is None:
            raise ValueError(f"{name} input is required in {self.mode} mode")
        axis, values, mask = raw
        if axis.shape != values.shape or axis.shape != mask.shape or axis.ndim != 2:
            raise ValueError(f"{name} axis, values, and mask must share shape (batch, points)")
        mask = mask.bool()
        if not torch.all(mask.any(-1)):
            raise ValueError(f"{name} contains an empty curve")
        scale = 1e12 if name == "time" else 1e9
        origin = self.spectrum_origin_m if name == "spectrum" else 0.
        coordinate = torch.zeros_like(axis) if self.mode == "no_coordinates" else (axis-origin) * scale
        safe_values = torch.where(mask, values, torch.zeros_like(values)).clamp_min(0).log1p()
        features = torch.stack((torch.where(mask, coordinate, torch.zeros_like(axis)), safe_values), -1)
        encoded = self.encoders[name](features)
        return (encoded * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

    def forward(self, *, time=None, spectrum=None):
        names = ("time",) if self.mode == "time_only" else (
            ("spectrum",) if self.mode == "spectrum_only" else ("time", "spectrum")
        )
        inputs = {"time": time, "spectrum": spectrum}
        return self.fuse(torch.cat([self._encode(name, inputs[name]) for name in names], -1))
