"""Ten OC classes; feasibility uses all labels, inversion uses stable positives."""

from dataclasses import replace

import torch

from .adjustable import AdjustablePosterior, FeasibilityMLP as _FeasibilityMLP
from ..simulator.laser_s_torch import LaserSPhysics


TASK_VERSION = 'single-pulse-lengths-oc-v3'
OC_FRACTIONS = tuple(i / 100 for i in range(5, 51, 5))


def _positive_batch(batch):
    mask = torch.as_tensor(batch['stable_single_pulse'], dtype=torch.bool,
                           device=batch['lengths_m'].device)
    if mask.shape != (len(batch['lengths_m']),) or not mask.any():
        raise ValueError('at least one stable-positive row required for inverse loss')
    selected = {}
    indices = mask.nonzero(as_tuple=False).flatten().tolist()
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim and len(value) == len(mask):
            selected[key] = value[mask]
        elif (isinstance(value, tuple) and value and all(isinstance(item, torch.Tensor)
              and item.ndim and len(item) == len(mask) for item in value)):
            selected[key] = tuple(item[mask] for item in value)
        elif isinstance(value, list) and len(value) == len(mask):
            selected[key] = [value[index] for index in indices]
        else:
            selected[key] = value
    return selected, mask


class AdjustablePosteriorV3(AdjustablePosterior):
    task_version = TASK_VERSION

    def __init__(self, model_type='edm', **kwargs):
        super().__init__(model_type, oc_fractions=OC_FRACTIONS, **kwargs)

    def select_training_batch(self, batch):
        return _positive_batch(batch)

    def training_loss(self, batch, allowed_mask=None):
        selected, mask = self.select_training_batch(batch)
        return super().training_loss(
            selected, None if allowed_mask is None else allowed_mask[mask])


class FeasibilityMLP(_FeasibilityMLP):
    def __init__(self):
        super().__init__(len(OC_FRACTIONS))


def build_reference_model(model_type='edm', **kwargs):
    return AdjustablePosteriorV3(model_type, **kwargs)


def reference_physics():
    reference = LaserSPhysics()
    return [replace(reference, output_fraction=ratio) for ratio in OC_FRACTIONS]
