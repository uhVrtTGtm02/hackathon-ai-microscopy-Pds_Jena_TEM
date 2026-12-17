"""Task loss, attention-supervision KL, its schedule and R2."""

import torch
import torch.nn.functional as F  # noqa: N812


def omega_raw(baseline: torch.Tensor) -> torch.Tensor:
    """clip(10 / A_baseline, 0.5, 2) per row; A = 0 gives 2. Uses the baseline only."""
    amp = baseline[:, 1:].detach().pow(2).sum(1).sqrt()
    return (10.0 / amp.clamp_min(1e-6)).clamp(0.5, 2.0)


def omega_scale(baseline: torch.Tensor) -> float:
    """Mean of omega_raw over epoch_000, so that the weights average to one there."""
    return omega_raw(baseline).mean().item()


def safe_norm(v: torch.Tensor) -> torch.Tensor:
    """Euclidean norm over the last axis with gradient 0 (not NaN) at the zero vector."""
    sq = v.pow(2).sum(-1)
    nonzero = sq > 0
    return torch.where(nonzero, torch.where(nonzero, sq, torch.ones_like(sq)).sqrt(), sq)


def task_loss(z: torch.Tensor, target: torch.Tensor, baseline: torch.Tensor, scale: float):
    """0.5 Huber(f error, 1) + omega Huber(|(u, v) error|, 1.5), batch mean."""
    f_err = F.huber_loss(z[:, 0], target[:, 0], delta=1.0, reduction="none")
    n = safe_norm(z[:, 1:] - target[:, 1:])
    a_err = F.huber_loss(n, torch.zeros_like(n), delta=1.5, reduction="none")
    return (0.5 * f_err + omega_raw(baseline) / scale * a_err).mean()


def target_attention(importance: torch.Tensor, weight: torch.Tensor):
    """[B, 2, 48, 89] KL targets: 0.9 * importance-weighted + 0.1 * pixel-count-weighted."""
    sq = importance.pow(2)
    raw = torch.stack([sq[:, 0], sq[:, 1] + sq[:, 2]], dim=1) * weight[:, None]
    uni = weight[:, None]
    norm = lambda t: t / t.sum((2, 3), keepdim=True).clamp_min(1e-30)  # noqa: E731
    return 0.9 * norm(raw) + 0.1 * norm(uni).expand_as(raw)


def kl_loss(log_att: torch.Tensor, importance: torch.Tensor, weight: torch.Tensor):
    """Mean over batch and the two maps of KL(T || A) over valid cells."""
    t = target_attention(importance, weight)
    valid = weight[:, None] > 0
    log_t = torch.log(t.clamp_min(1e-30))
    return torch.where(valid, t * (log_t - log_att), torch.zeros_like(t)).sum((2, 3)).mean()


def lam(epoch: int) -> float:
    """KL weight: 0.1 for epoch indices 0-4, then linear (from 0.1 at index 4) to 0 at index 15."""
    return 0.1 * min(1.0, max(0.0, (15 - epoch) / 11))


def total_loss(parts, target, batch, scale: float, lam_value: float, supervised: bool):
    """(total, task, kl); the KL term is only computed for supervised models."""
    task = task_loss(parts.z, target, batch.baseline, scale)
    if not supervised:
        return task, task, torch.zeros_like(task)
    kl = kl_loss(parts.log_att, batch.importance, parts.weight)
    return task + lam_value * kl, task, kl


def r2(z: torch.Tensor, target: torch.Tensor) -> list[float]:
    """Per-parameter 1 - SSE/SST about zero (no mean removal)."""
    return (1 - (z - target).pow(2).sum(0) / target.pow(2).sum(0)).tolist()
