"""One small residual FiLM network shared by EDM and rectified flow."""
import math
import torch
from torch import nn


class ConditionalMLP(nn.Module):
    def __init__(self, condition_dim=128, hidden_dim=128, latent_dim=3):
        super().__init__()
        self.register_buffer('frequencies', 2 ** torch.arange(8, dtype=torch.float32))
        self.input = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
                          nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)) for _ in range(3)
        ])
        self.film = nn.ModuleList([nn.Linear(condition_dim+17, 2*hidden_dim) for _ in range(3)])
        self.output = nn.Linear(hidden_dim, latent_dim)
        with torch.no_grad():
            self.output.weight.mul_(.01)
            self.output.bias.zero_()
            for layer in self.film:
                layer.weight.mul_(.01)
                layer.bias.zero_()

    def forward(self, state, level, condition):
        phase = level[:, None] * self.frequencies * math.pi
        context = torch.cat((condition, level[:, None], phase.sin(), phase.cos()), -1)
        h = self.input(state)
        for block, film in zip(self.blocks, self.film):
            scale, shift = film(context).chunk(2, -1)
            h = h + .1 * ((1+scale)*block(h)+shift)
        return self.output(h)
