"""Helmert ILR coordinates for positive four-part, four-metre lengths."""

import math

import torch


def _helmert(*, device, dtype):
    return torch.tensor(
        ((1 / math.sqrt(2), -1 / math.sqrt(2), 0, 0),
         (1 / math.sqrt(6), 1 / math.sqrt(6), -2 / math.sqrt(6), 0),
         (1 / math.sqrt(12), 1 / math.sqrt(12), 1 / math.sqrt(12), -3 / math.sqrt(12))),
        device=device, dtype=dtype,
    )


def lengths_to_ilr(lengths_m):
    """Map positive four-metre lengths to three unconstrained coordinates."""
    if not isinstance(lengths_m, torch.Tensor) or lengths_m.shape[-1:] != (4,):
        raise ValueError("lengths_m must be a tensor ending in four components")
    if (not torch.isfinite(lengths_m).all() or not torch.all(lengths_m > 0)
            or not torch.allclose(lengths_m.sum(-1), torch.full_like(lengths_m.sum(-1), 4.0),
                                   rtol=0, atol=1e-6)):
        raise ValueError("lengths_m must be finite, positive, and total four metres")
    log_parts = lengths_m.log()
    clr = log_parts - log_parts.mean(-1, keepdim=True)
    return clr @ _helmert(device=lengths_m.device, dtype=lengths_m.dtype).T


def ilr_to_lengths(coordinates):
    """Decode ILR coordinates to positive lengths summing to exactly four metres."""
    if not isinstance(coordinates, torch.Tensor) or coordinates.shape[-1:] != (3,):
        raise ValueError("coordinates must be a tensor ending in three ILR values")
    if not torch.isfinite(coordinates).all():
        raise ValueError("coordinates must be finite")
    clr = coordinates @ _helmert(device=coordinates.device, dtype=coordinates.dtype)
    return (torch.softmax(clr.double(), dim=-1) * 4.0).to(coordinates.dtype)
