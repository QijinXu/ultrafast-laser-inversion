"""Minimal conditional DDPM in the three-dimensional Task A ILR space."""

import torch
from torch import nn
from torch.nn import functional as F

from .ilr4m import ilr_to_lengths, lengths_to_ilr


class PosteriorDiffusion(nn.Module):
    def __init__(self, condition_dim=128, hidden_dim=128, diffusion_steps=100):
        super().__init__()
        if diffusion_steps < 2:
            raise ValueError("diffusion_steps must be at least two")
        self.diffusion_steps = diffusion_steps
        self.clean_predictor = nn.Sequential(
            nn.Linear(condition_dim + 4, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 3),
        )
        betas = torch.linspace(1e-4, 2e-2, diffusion_steps)
        alphas = 1 - betas
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alphas.cumprod(0))

    def _predict(self, noisy, condition, steps):
        time = steps.to(noisy.dtype).unsqueeze(-1) / (self.diffusion_steps - 1)
        return self.clean_predictor(torch.cat((noisy, condition, time), -1))

    def training_terms(self, lengths_m, condition):
        target = lengths_to_ilr(lengths_m)
        if condition.ndim != 2 or condition.shape[0] != target.shape[0]:
            raise ValueError("condition must have shape (batch, condition_dim)")
        steps = torch.randint(self.diffusion_steps, (target.shape[0],), device=target.device)
        noise = torch.randn_like(target)
        alpha_bar = self.alpha_bars[steps].to(target.dtype).unsqueeze(-1)
        noisy = alpha_bar.sqrt() * target + (1 - alpha_bar).sqrt() * noise
        predicted = self._predict(noisy, condition, steps)
        return F.mse_loss(predicted, target), predicted

    def forward(self, lengths_m, condition):
        return self.training_terms(lengths_m, condition)[0]

    def sample(self, condition, N=50):
        if condition.ndim != 2 or N < 1:
            raise ValueError("condition must be rank two and N must be positive")
        batch = condition.shape[0]
        condition = condition[:, None, :].expand(batch, N, -1).reshape(batch * N, -1)
        sample = torch.randn(batch * N, 3, device=condition.device, dtype=condition.dtype)
        for step in reversed(range(self.diffusion_steps)):
            steps = torch.full((sample.shape[0],), step, device=sample.device, dtype=torch.long)
            predicted = self._predict(sample, condition, steps)
            if step == 0:
                sample = predicted
                continue
            alpha = self.alphas[step].to(sample.dtype)
            alpha_bar = self.alpha_bars[step].to(sample.dtype)
            previous_alpha_bar = self.alpha_bars[step - 1].to(sample.dtype)
            beta = self.betas[step].to(sample.dtype)
            mean = (previous_alpha_bar.sqrt() * beta / (1 - alpha_bar) * predicted
                    + alpha.sqrt() * (1 - previous_alpha_bar) / (1 - alpha_bar) * sample)
            variance = beta * (1 - previous_alpha_bar) / (1 - alpha_bar)
            sample = mean + variance.sqrt() * torch.randn_like(sample)
        return ilr_to_lengths(sample).reshape(batch, N, 4)
