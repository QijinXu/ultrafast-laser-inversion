"""Straight noise-to-data conditional flow without reflow or distillation."""
import torch
from torch import nn
from .conditional_mlp import ConditionalMLP
from .ilr4m import lengths_to_ilr, ilr_to_lengths


class ConditionalRectifiedFlow(nn.Module):
    def __init__(self, condition_dim=128, hidden_dim=128, latent_dim=3):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = ConditionalMLP(condition_dim, hidden_dim, latent_dim)

    def clean_estimate(self, state, level, condition):
        t = torch.as_tensor(level, dtype=state.dtype, device=state.device).reshape(-1)
        return state+(1-t[:, None])*self.net(state, t, condition)

    def training_loss(self, parameters, condition):
        if self.latent_dim != 3:
            raise ValueError('four-length ILR is available only for historical latent_dim=3')
        return self.training_loss_latent(lengths_to_ilr(parameters), condition)

    def training_loss_latent(self, target, condition):
        if target.shape != (len(condition), self.latent_dim):
            raise ValueError('target must match batch and latent dimension')
        noise = torch.randn_like(target)
        t = torch.rand(len(target), device=target.device, dtype=target.dtype)
        state = (1-t[:, None])*noise+t[:, None]*target
        velocity = self.net(state, t, condition)
        return (velocity-(target-noise)).square().mean(), state+(1-t[:, None])*velocity

    @torch.no_grad()
    def sample(self, condition, num_samples=50, num_steps=8):
        if self.latent_dim != 3:
            raise ValueError('use sample_latent with the device-specific length decoder')
        return ilr_to_lengths(self.sample_latent(condition, num_samples, num_steps))

    @torch.no_grad()
    def sample_latent(self, condition, num_samples=50, num_steps=8):
        if condition.ndim != 2 or num_samples < 1 or num_steps < 1:
            raise ValueError('rank-two condition and positive sample/step counts required')
        batch = condition.shape[0]
        condition = condition.repeat_interleave(num_samples, 0)
        state = torch.randn(len(condition), self.latent_dim, device=condition.device, dtype=condition.dtype)
        h = 1/num_steps
        for step in range(num_steps):
            t = state.new_full((len(state),), step*h)
            velocity = self.net(state, t, condition)
            proposed = state+h*velocity
            state = state+h*(velocity+self.net(proposed, t+h, condition))/2
        return state.reshape(batch, num_samples, self.latent_dim)
