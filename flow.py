"""Rectified / conditional flow-matching utilities.

We predict single-cell gene expression with a generative flow-matching head,
modelling the *distribution* of expression (Phoenix / STFlow style) rather than
doing point regression (GHIST style). This captures co-expression structure and
cell-cell coupling that per-cell MSE regression cannot.

Formulation (rectified flow):
    z0 ~ N(0, I)                         # prior noise
    z1 ~ data                            # log-normalised cell expression
    zt = (1 - t) z0 + t z1               # linear interpolation
    v(z_t, t, c) = z1 - z0               # target velocity
    L_flow = || v_theta(z_t, t, c) - (z1 - z0) ||^2
"""

from __future__ import annotations

import torch
import torch.nn as nn


def sample_prior(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.randn(*shape, device=device)


def interpolate(z0: torch.Tensor, z1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Linear interpolation zt = (1-t) z0 + t z1. `t` broadcast over the last dims."""
    t = t.reshape(-1, *([1] * (z0.dim() - 1)))
    return (1.0 - t) * z0 + t * z1


def flow_matching_loss(
    velocity_fn,
    z1: torch.Tensor,
    condition: torch.Tensor,
    t_min: float = 0.0,
    t_max: float = 1.0,
) -> torch.Tensor:
    z0 = sample_prior(z1.shape, z1.device)
    t = torch.rand(z1.shape[0], 1, device=z1.device) * (t_max - t_min) + t_min
    zt = interpolate(z0, z1, t)
    v_pred = velocity_fn(zt, t, condition)
    target = z1 - z0
    return ((v_pred - target) ** 2).mean()


@torch.no_grad()
def sample(
    velocity_fn,
    condition: torch.Tensor,
    n_genes: int,
    n_steps: int = 100,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Euler integration of the learned velocity field from noise to data."""
    device = device or condition.device
    z = sample_prior((condition.shape[0], n_genes), device)
    dt = 1.0 / n_steps
    t = torch.zeros(condition.shape[0], 1, device=device)
    for _ in range(n_steps):
        v = velocity_fn(z, t, condition)
        z = z + v * dt
        t = t + dt
    return z


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal time embedding (DDPM style)."""

    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=t.device, dtype=torch.float32)
            * (torch.log(torch.tensor(self.max_period, dtype=torch.float32)) / half)
        )
        args = t.reshape(-1, 1) * freqs.reshape(1, -1)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
