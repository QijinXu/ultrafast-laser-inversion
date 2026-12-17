"""Mixed OC classification and three-parameter generation for the long cavity."""

import torch
from torch import nn
from torch.nn import functional as F

from laser_inv.data.dispersion_design import OUTPUT_FRACTIONS
from .dual_domain_encoder import DualDomainEncoder
from .edm import ConditionalEDM
from .rectified_flow import ConditionalRectifiedFlow


class DispersionPosterior(nn.Module):
    def __init__(self, model_type="edm", sigma_data=1.0):
        super().__init__()
        if model_type not in ("edm", "rf"):
            raise ValueError("model_type must be edm or rf")
        self.model_type = model_type
        self.register_buffer("bounds", torch.tensor([[14., 16.], [10.5, 12.5], [25., 95.]]))
        self.encoder = DualDomainEncoder(spectrum_origin_m=1565.4e-9)
        self.classifier = nn.Linear(128, len(OUTPUT_FRACTIONS))
        self.oc_embedding = nn.Embedding(len(OUTPUT_FRACTIONS), 128)
        self.generator = (ConditionalEDM(sigma_data=sigma_data) if model_type == "edm"
                          else ConditionalRectifiedFlow())

    def _decode(self, latent):
        bounds = self.bounds.to(latent)
        return bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * latent.sigmoid()

    def _encode(self, parameters):
        bounds = self.bounds.to(parameters)
        unit = (parameters - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        if parameters.ndim != 2 or parameters.shape[1] != 3 or not torch.isfinite(unit).all() or not ((unit >= 0) & (unit <= 1)).all():
            raise ValueError("parameters outside frozen EDF/SMF/pump bounds")
        return torch.logit(unit.clamp(1e-6, 1 - 1e-6))

    def condition(self, batch):
        return self.encoder(time=batch["time"], spectrum=batch["spectrum"])

    def training_loss(self, batch):
        condition = self.condition(batch)
        oc_class = batch["oc_class"].to(device=condition.device, dtype=torch.long)
        target = self._encode(batch["parameters"].to(condition))
        if oc_class.shape != (len(condition),) or not ((oc_class >= 0) & (oc_class < len(OUTPUT_FRACTIONS))).all():
            raise ValueError("invalid OC class targets")
        generation, clean = self.generator.training_loss_latent(
            target, condition + self.oc_embedding(oc_class))
        return {"classification": F.cross_entropy(self.classifier(condition), oc_class),
                "generation": generation}, self._decode(clean)

    @torch.no_grad()
    def sample(self, batch, num_samples=50, num_steps=None):
        if num_samples < 1:
            raise ValueError("positive candidate count required")
        condition = self.condition(batch)
        oc_class = torch.multinomial(self.classifier(condition).softmax(-1),
                                     num_samples, replacement=True)
        flat_class = oc_class.flatten()
        conditional = condition.repeat_interleave(num_samples, 0) + self.oc_embedding(flat_class)
        steps = (18 if self.model_type == "edm" else 8) if num_steps is None else num_steps
        latent = self.generator.sample_latent(conditional, 1, steps).squeeze(1)
        return {"oc_class": oc_class,
                "parameters": self._decode(latent).reshape(len(condition), num_samples, 3)}
