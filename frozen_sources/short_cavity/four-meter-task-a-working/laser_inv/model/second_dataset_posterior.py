"""Conditional EDM or RF posterior for the frozen 1017 short-cavity dataset."""

import torch
from torch import nn
from torch.nn import functional as F

from .dual_domain_encoder import DualDomainEncoder
from .edm import ConditionalEDM
from .rectified_flow import ConditionalRectifiedFlow


class SecondDatasetPosterior(nn.Module):
    def __init__(self, sigma_data=1.0, *, model_type="edm"):
        super().__init__()
        if model_type not in ("edm", "rf"):
            raise ValueError("model_type must be edm or rf")
        self.model_type = model_type
        self.register_buffer("bounds", torch.tensor([[.4, .45], [4.7, 4.9], [90., 110.]]))
        self.encoder = DualDomainEncoder(spectrum_origin_m=1559.3e-9)
        self.classifier = nn.Linear(128, 3)
        self.oc_embedding = nn.Embedding(3, 128)
        self.generator = (ConditionalEDM(sigma_data=sigma_data) if model_type == "edm"
                          else ConditionalRectifiedFlow())

    def _decode(self, latent):
        bounds = self.bounds.to(latent)
        return bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * latent.sigmoid()

    def _encode(self, parameters):
        bounds = self.bounds.to(parameters)
        unit = (parameters - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        if (parameters.ndim != 2 or parameters.shape[1] != 3
                or not torch.isfinite(unit).all()
                or not ((unit >= 0) & (unit <= 1)).all()):
            raise ValueError("parameters outside frozen EDF/SMF/pump bounds")
        return torch.logit(unit.clamp(1e-6, 1 - 1e-6))

    def condition(self, batch):
        return self.encoder(time=batch["time"], spectrum=batch["spectrum"])

    def training_loss(self, batch):
        condition = self.condition(batch)
        oc_class = batch["oc_class"].to(device=condition.device, dtype=torch.long)
        target = self._encode(batch["parameters"].to(condition))
        if oc_class.shape != (len(condition),) or not ((oc_class >= 0) & (oc_class < 3)).all():
            raise ValueError("invalid OC class targets")
        generation, clean = self.generator.training_loss_latent(
            target, condition + self.oc_embedding(oc_class))
        return {"classification": F.cross_entropy(self.classifier(condition), oc_class),
                "generation": generation}, self._decode(clean)

    def weighted_training_loss(self, batch, owner, oc_class, parameters, weights):
        """Exact per-observation compatible-label average in one EDM batch."""
        condition = self.condition(batch)
        owner = owner.to(device=condition.device, dtype=torch.long)
        oc_class = oc_class.to(device=condition.device, dtype=torch.long)
        weights = weights.to(condition)
        target = self._encode(parameters.to(condition))
        selected = condition[owner]
        classification = (F.cross_entropy(self.classifier(selected), oc_class,
                                          reduction="none") * weights).sum() / len(condition)
        sigma = (torch.randn(len(target), device=target.device,
                             dtype=target.dtype) * 1.2 - 1.2).exp()
        state = target + sigma[:, None] * torch.randn_like(target)
        clean = self.generator.clean_estimate(
            state, sigma, selected + self.oc_embedding(oc_class))
        factor = (sigma.square() + self.generator.sigma_data.square()) / (
            sigma * self.generator.sigma_data).square()
        generation = ((factor[:, None] * (clean - target).square()).mean(-1)
                      * weights).sum() / len(condition)
        return {"classification": classification, "generation": generation}

    @torch.no_grad()
    def sample(self, batch, num_samples=50, num_steps=None):
        if num_samples < 1:
            raise ValueError("positive candidate count required")
        condition = self.condition(batch)
        oc_class = torch.multinomial(
            self.classifier(condition).softmax(-1), num_samples, replacement=True)
        flat_class = oc_class.flatten()
        conditional = condition.repeat_interleave(num_samples, 0) + self.oc_embedding(flat_class)
        steps = (18 if self.model_type == "edm" else 8) if num_steps is None else num_steps
        latent = self.generator.sample_latent(conditional, 1, steps).squeeze(1)
        return {"oc_class": oc_class,
                "parameters": self._decode(latent).reshape(len(condition), num_samples, 3)}
