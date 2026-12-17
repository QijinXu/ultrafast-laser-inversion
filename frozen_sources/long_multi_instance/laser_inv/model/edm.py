"""Conditional EDM in physical ILR coordinates; Karras et al. (2022)."""
import torch
from torch import nn
from .conditional_mlp import ConditionalMLP
from .ilr4m import lengths_to_ilr, ilr_to_lengths


class ConditionalEDM(nn.Module):
    def __init__(self, condition_dim=128, hidden_dim=128, sigma_data=.5, latent_dim=3):
        super().__init__()
        if sigma_data <= 0:
            raise ValueError('sigma_data must be positive')
        self.latent_dim = latent_dim
        self.net = ConditionalMLP(condition_dim, hidden_dim, latent_dim)
        self.register_buffer('sigma_data', torch.tensor(float(sigma_data)))

    def clean_estimate(self, state, level, condition):
        sigma = torch.as_tensor(level, device=state.device, dtype=state.dtype).reshape(-1, 1)
        denominator = (sigma.square()+self.sigma_data.square()).sqrt()
        skip = self.sigma_data.square()/denominator.square()
        out = sigma*self.sigma_data/denominator
        noise_level = sigma.clamp_min(torch.finfo(state.dtype).tiny).log().flatten()/4
        return skip*state + out*self.net(state/denominator, noise_level, condition)

    def training_loss(self, parameters, condition):
        if self.latent_dim != 3:
            raise ValueError('four-length ILR is available only for historical latent_dim=3')
        return self.training_loss_latent(lengths_to_ilr(parameters), condition)

    def training_loss_latent(self, target, condition):
        if target.shape != (len(condition), self.latent_dim):
            raise ValueError('target must match batch and latent dimension')
        sigma = (torch.randn(target.shape[0], device=target.device, dtype=target.dtype)*1.2-1.2).exp()
        state = target+sigma[:, None]*torch.randn_like(target)
        clean = self.clean_estimate(state, sigma, condition)
        weight = (sigma.square()+self.sigma_data.square())/(sigma*self.sigma_data).square()
        return (weight[:, None]*(clean-target).square()).mean(), clean

    @torch.no_grad()
    def sample(self, condition, num_samples=50, num_steps=18):
        if self.latent_dim != 3:
            raise ValueError('use sample_latent with the device-specific length decoder')
        return ilr_to_lengths(self.sample_latent(condition, num_samples, num_steps))

    @torch.no_grad()
    def sample_latent(self, condition, num_samples=50, num_steps=18):
        if condition.ndim != 2 or num_samples < 1 or num_steps < 2:
            raise ValueError('rank-two condition, positive count and at least two steps required')
        batch = condition.shape[0]
        condition = condition.repeat_interleave(num_samples, 0)
        grid = torch.linspace(0, 1, num_steps, device=condition.device, dtype=torch.float64)
        sigmas = (80**(1/7)+grid*(.002**(1/7)-80**(1/7)))**7
        sigmas = torch.cat((sigmas, sigmas.new_zeros(1)))
        state = torch.randn(len(condition), self.latent_dim, device=condition.device,
                            dtype=condition.dtype)*sigmas[0].to(condition.dtype)
        for index in range(num_steps):
            sigma, following = sigmas[index].to(condition.dtype), sigmas[index+1].to(condition.dtype)
            level = sigma.expand(len(state))
            clean = self.clean_estimate(state, level, condition)
            velocity = (state-clean)/sigma
            proposed = state+(following-sigma)*velocity
            if index < num_steps-1:
                next_clean = self.clean_estimate(proposed, following.expand(len(state)), condition)
                next_velocity = (proposed-next_clean)/following
                state = state+(following-sigma)*(velocity+next_velocity)/2
            else:
                state = proposed
        return state.reshape(batch, num_samples, self.latent_dim)
