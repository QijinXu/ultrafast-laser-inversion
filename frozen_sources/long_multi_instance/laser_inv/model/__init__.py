"""Minimal Task A posterior model."""

from .dual_domain_encoder import DualDomainEncoder
from .posterior_diffusion import PosteriorDiffusion

__all__ = ["DualDomainEncoder", "PosteriorDiffusion"]
