"""Five discrete OC ratios and directly generated, independently bounded lengths."""
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from ..data.adjustable import GROUP_INDICES, LENGTH_BOUNDS_M, OC_FRACTIONS, TASK_VERSION
from ..simulator.laser_s_torch import LaserSPhysics
from .hybrid import DeviceLengthDecoder, HybridPosterior


class IndependentLengthDecoder(DeviceLengthDecoder):
    def __init__(self, num_classes=5):
        super().__init__([LENGTH_BOUNDS_M[0]]*num_classes, [GROUP_INDICES]*num_classes)
        self.register_buffer('length_bounds_m', torch.tensor(LENGTH_BOUNDS_M, dtype=torch.float64))

    def decode(self, latent, device_ids):
        self._rows(latent, device_ids)
        lo, hi = self.length_bounds_m.to(latent).unbind(-1)
        return lo + (hi-lo)*latent.sigmoid()

    def valid(self, lengths, device_ids):
        self._rows(lengths, device_ids)
        lo, hi = self.length_bounds_m.to(lengths).unbind(-1)
        frequency = self.repetition_hz(lengths, device_ids)
        # Tensor precision at physical boundary points, not a projection or clipping.
        tol = 8*torch.finfo(lengths.dtype).eps
        return (((lengths >= lo-tol) & (lengths <= hi+tol)).all(-1)
                & (frequency >= 30e6*(1-tol)) & (frequency <= 40e6*(1+tol)))

    def encode(self, lengths, device_ids):
        if not self.valid(lengths, device_ids).all():
            raise ValueError('label violates independent length or repetition range')
        lo, hi = self.length_bounds_m.to(lengths).unbind(-1)
        return torch.logit(((lengths-lo)/(hi-lo)).clamp(1e-6, 1-1e-6))


class AdjustablePosterior(HybridPosterior):
    task_version = TASK_VERSION
    class_key = 'oc_class'

    def __init__(self, model_type='edm', *, oc_fractions=OC_FRACTIONS, **kwargs):
        self.oc_fractions = tuple(oc_fractions)
        super().__init__(IndependentLengthDecoder(len(self.oc_fractions)), model_type, **kwargs)

    def training_loss(self, batch, allowed_mask=None):
        if 'device_ids' in batch:
            raise ValueError('historical device IDs are not the five-OC task')
        return super().training_loss({**batch, 'device_ids': batch['oc_class']}, allowed_mask)

    def sample(self, batch, num_samples=50, num_steps=None, allowed_mask=None):
        result = super().sample(batch, num_samples, num_steps, allowed_mask)
        result['oc_class'] = result.pop('device_ids')
        result['static_valid'] = self.decoder.valid(
            result['lengths_m'].reshape(-1, 2), result['oc_class'].flatten()).reshape_as(result['oc_class'])
        return result


def build_reference_model(model_type='edm', **kwargs):
    return AdjustablePosterior(model_type, **kwargs)


def reference_physics():
    reference = LaserSPhysics()
    return [replace(reference, output_fraction=ratio) for ratio in OC_FRACTIONS]


class FeasibilityMLP(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer('length_bounds_m', torch.tensor(LENGTH_BOUNDS_M))
        self.net = nn.Sequential(nn.Linear(2+num_classes, 64), nn.SiLU(), nn.Linear(64, 64),
                                 nn.SiLU(), nn.Linear(64, 1))

    def forward(self, lengths_m, oc_class):
        if (lengths_m.ndim != 2 or lengths_m.shape[1] != 2
                or oc_class.shape != (len(lengths_m),) or oc_class.dtype != torch.long
                or not torch.isfinite(lengths_m).all()
                or not ((oc_class >= 0) & (oc_class < self.num_classes)).all()):
            raise ValueError('finite two-length rows and valid OC IDs required')
        lo, hi = self.length_bounds_m.to(lengths_m).unbind(-1)
        values = torch.cat(((lengths_m-lo)/(hi-lo),
                            F.one_hot(oc_class, self.num_classes).to(lengths_m)), -1)
        return self.net(values).squeeze(-1)
