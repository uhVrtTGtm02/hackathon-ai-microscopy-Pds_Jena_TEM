"""Tolerance-scaled Huber loss on (f, u, v) in nm. It uses the true parameters only."""

import torch
import torch.nn.functional as F

FOCUS_TOL, AMP_TOL = 5.0, 3.0  # nm: organisers' tolerances (the third is 10 degrees)
AXIS_NM_PER_AMP = 2.865  # across-error tolerance is A / 2.865 nm for a 10 degree axis error
NO_ASTIGMATISM = 0.1  # nm


def _huber(x: torch.Tensor) -> torch.Tensor:
    return F.huber_loss(x, torch.zeros_like(x), reduction="none", delta=1.0)


def tolerance_loss(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of H(e_f/5) + H(e_r/3) + H(c e_t) for [B, 3] (f, u, v) tensors.

    e_r and e_t are the (u, v) error along and across the true direction (cos 2theta, sin 2theta).
    """
    pred, truth = pred.float(), truth.detach().float()
    e = pred - truth
    amplitude = torch.hypot(truth[:, 1], truth[:, 2])
    small = amplitude < NO_ASTIGMATISM
    safe = torch.where(small, torch.ones_like(amplitude), amplitude)
    nx = torch.where(small, torch.ones_like(amplitude), truth[:, 1] / safe)
    ny = torch.where(small, torch.zeros_like(amplitude), truth[:, 2] / safe)
    along = e[:, 1] * nx + e[:, 2] * ny
    across = e[:, 2] * nx - e[:, 1] * ny
    weight = (amplitude / AMP_TOL).clamp(max=1.0) * (AXIS_NM_PER_AMP / safe) ** 2
    weight = torch.where(small, torch.full_like(weight, 1 / AMP_TOL**2), weight.clamp(0.0225, 1.0))
    total = _huber(e[:, 0] / FOCUS_TOL) + _huber(along / AMP_TOL) + _huber(weight.sqrt() * across)
    return total.mean()
