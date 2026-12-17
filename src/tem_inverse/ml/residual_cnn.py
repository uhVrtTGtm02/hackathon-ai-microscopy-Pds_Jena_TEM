"""Residual CNN (M6) on the polar spectrum, with a baseline correction read out by attention pooling.

The network code is the research module models.py without numerical change. The stored input X has
six channels (observed log amplitude, fitted template, residual, scaled radius, cos 2phi, sin 2phi).
The first convolution takes five maps built in ResidualCNN.maps: the residual (channel 2), the
template (channel 1), the scaled radius (channel 3), and sin psi and cos psi, where psi is the CTF
phase recomputed from the baseline. Channels 0, 4 and 5 are not read. The angles enter again only
when the second attention head is pooled with cos 2phi and sin 2phi (module constants, not X).
"""

import json
from functools import cache
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from ..part_a import LensEstimate, to_physical
from ..part_a.estimator import valid_mask
from .checkpoints import checked_path

N_SECTORS, N_RADII, FIRST_RADIUS, SECTOR_DEG = 48, 89, 15, 3.75
FOCUS_CALIBRATION_NM = 1.15
CS = 1.2e7  # angstrom
VOLT = 200e3
LAMBDA = 12.2643 / np.sqrt(VOLT * (1 + 0.978476e-6 * VOLT))  # angstrom
Q_STEP = 0.005  # 1/angstrom per radius index
ATTENTIONS = ("uniform", "full", "radial")
WIDTH = 16


def cell_counts() -> torch.Tensor:
    """[48, 89] number of Fourier pixels in each polar cell (16,620 in total, 14 empty cells)."""
    i, j = np.meshgrid(np.arange(104), np.arange(-103, 104), indexing="ij")
    r2 = i**2 + j**2
    keep = (r2 >= 225) & (r2 < 10816) & ((i > 0) | ((i == 0) & (j > 0)))
    i, j, r2 = i[keep], j[keep], r2[keep]
    sector = np.floor(np.degrees(np.arctan2(i, j)) / SECTOR_DEG + 1e-9).astype(int)
    radius = np.floor(np.sqrt(r2) + 1e-9).astype(int) - FIRST_RADIUS
    counts = np.zeros((N_SECTORS, N_RADII))
    np.add.at(counts, (sector, radius), 1)
    return torch.tensor(counts, dtype=torch.float32)


_PHI = torch.deg2rad((torch.arange(N_SECTORS, dtype=torch.float64) + 0.5) * SECTOR_DEG)[:, None]
_Q = Q_STEP * (torch.arange(N_RADII, dtype=torch.float64) + FIRST_RADIUS + 0.5)[None]
_COS2, _SIN2 = torch.cos(2 * _PHI), torch.sin(2 * _PHI)


def phase(baseline: torch.Tensor) -> torch.Tensor:
    """[B, 48, 89] psi at the cell centres for the raw fit (baseline minus the focus calibration)."""
    f, u, v = (baseline.double()[:, k, None, None] for k in range(3))
    f = f - FOCUS_CALIBRATION_NM
    defocus = f + u * _COS2.to(f.device) + v * _SIN2.to(f.device)
    q = _Q.to(f.device)
    return 20 * np.pi * LAMBDA * q**2 * defocus + np.pi * CS * LAMBDA**3 * q**4


class Parts(NamedTuple):
    z: torch.Tensor  # [B, 3] standardised (f, u, v) correction
    att: torch.Tensor  # [B, 2, 48, 89] attention for f and for the astigmatism a (0 in empty cells)
    log_att: torch.Tensor  # same shape; 0 in empty cells
    values: torch.Tensor  # [B, 2, 48, 89] value maps e_f, e_a
    logits: torch.Tensor  # [B, 2, 48, 89] raw attention head output
    weight: torch.Tensor  # [B, 48, 89] n_c times valid_mask


def pool(att: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """[B, 3] standardised (f, u, v) from attention [B, 2, 48, 89] and value maps (the one place)."""
    pooled = (att * values).sum((2, 3))
    cos2, sin2 = _COS2.to(values), _SIN2.to(values)
    z_u = 2 * (att[:, 1] * values[:, 1] * cos2).sum((1, 2))
    z_v = 2 * (att[:, 1] * values[:, 1] * sin2).sum((1, 2))
    return torch.stack([pooled[:, 0], z_u, z_v], dim=1)


def combine(
    values: torch.Tensor,
    logits: torch.Tensor,
    n_c: torch.Tensor,
    mask: torch.Tensor,
    attention: str,
) -> Parts:
    """Attention-pool value maps. A = n_c exp(l) / sum(n_c exp(l)) with l = 3 tanh(raw / 3)."""
    weight = n_c.to(values.dtype) * mask.to(values.dtype)
    w = weight[:, None]
    if attention == "uniform":
        l_ = torch.zeros_like(logits)
    else:
        l_ = 3 * torch.tanh(logits / 3)
        if attention == "radial":
            mean = (w * l_).sum(2, keepdim=True) / w.sum(2, keepdim=True).clamp_min(1e-12)
            l_ = mean.expand_as(l_)
    s = torch.log(w) + l_  # -inf where the cell holds no pixel
    log_att = s - torch.logsumexp(s, dim=(2, 3), keepdim=True)
    att = log_att.exp()
    log_att = log_att.masked_fill(w == 0, 0.0)
    return Parts(pool(att, values), att, log_att, values, logits, weight)


class _Conv(nn.Module):
    """Conv (3 sectors, 5 radii): circular over sectors, replicate over radii, no shrinkage."""

    def __init__(self, c_in: int, c_out: int, dilation: int = 1) -> None:
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv2d(c_in, c_out, (3, 5), dilation=(1, dilation))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, 0, 1, 1), mode="circular")
        return self.conv(F.pad(x, (self.pad, self.pad, 0, 0), mode="replicate"))


class ResidualCNN(nn.Module):
    """(x, baseline, valid_mask) -> z [B, 3]; 8,996 parameters for every attention variant."""

    def __init__(self, attention: str) -> None:
        super().__init__()
        if attention not in ATTENTIONS:
            raise ValueError(f"unknown attention {attention!r}; known: {list(ATTENTIONS)}")
        self.attention = attention
        self.c1, self.c2, self.c3 = _Conv(5, WIDTH), _Conv(WIDTH, WIDTH), _Conv(WIDTH, WIDTH, 2)
        self.value_head, self.attn_head = nn.Conv2d(WIDTH, 2, 1), nn.Conv2d(WIDTH, 2, 1)
        for head in (self.value_head, self.attn_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("n_c", cell_counts())

    def maps(self, x, baseline, mask, counts: torch.Tensor | None = None) -> Parts:
        """counts: pixel counts per row [B, 48, 89], needed only for reflected training rows."""
        n_c = self.n_c if counts is None else counts
        m = mask.to(x.dtype)
        data = torch.stack([x[:, 2] / 0.5, x[:, 1] / 0.5, (x[:, 3] - 0.55) / 0.25], dim=1)
        psi = phase(baseline).to(x.dtype)
        inp = torch.cat([data * m[:, None], psi.sin()[:, None], psi.cos()[:, None]], dim=1)
        h = F.silu(self.c1(inp))
        h = h + F.silu(self.c2(h))
        h = h + F.silu(self.c3(h))
        return combine(self.value_head(h), self.attn_head(h), n_c, mask, self.attention)

    def forward(self, x: torch.Tensor, baseline: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.maps(x, baseline, mask).z


def build_model(attention: str, seed: int) -> nn.Module:
    """Construct a variant with weights fixed by seed (identical across variants)."""
    torch.manual_seed(seed)
    return ResidualCNN(attention)


F_RANGE, A_MAX = (-150.0, -20.0), 40.0


class Prediction(NamedTuple):
    lens: LensEstimate
    attention: np.ndarray  # [2, 48, 89] weights for defocus and for the astigmatism, each sums to 1


@cache
def _load(models_dir):
    """The M6 network and its target scales, from files whose SHA-256 has been checked."""
    net = ResidualCNN("full")
    net.load_state_dict(
        torch.load(checked_path("best_M6.pt", models_dir), map_location="cpu", weights_only=True)
    )
    scales = json.loads(checked_path("standardizer.json", models_dir).read_text(encoding="utf-8"))
    return net.eval(), torch.tensor(scales["std"])


def _clip(fuv):
    """Focus into [-150, -20] nm and amplitude at most 40 nm, the angle kept."""
    fuv = fuv.copy()
    fuv[:, 0] = np.clip(fuv[:, 0], *F_RANGE)
    amp = np.hypot(fuv[:, 1], fuv[:, 2])
    fuv[:, 1:] *= np.where(amp > A_MAX, A_MAX / np.where(amp > 0, amp, 1.0), 1.0)[:, None]
    return fuv


@torch.no_grad()
def predict_batch(x, baseline, models_dir=None):
    """M6 for stacked features: x [N, 6, 48, 89] and baseline [N, 3] float32 from part_a.features."""
    net, std = _load(models_dir)
    x, baseline = (
        torch.from_numpy(np.asarray(x, np.float32)),
        torch.from_numpy(np.asarray(baseline, np.float32)),
    )
    mask = torch.from_numpy(valid_mask())[None].expand(len(x), -1, -1)
    parts = net.maps(x, baseline, mask)
    delta = (parts.z * std).numpy().astype(float)
    fuv = _clip(baseline.numpy().astype(float) + delta)
    attention = parts.att.numpy()
    return [Prediction(to_physical(*row), att) for row, att in zip(fuv, attention, strict=True)]


def predict(x, baseline, models_dir=None):
    """M6 for one image: x [6, 48, 89] and baseline [3] as returned by part_a.features."""
    return predict_batch(np.asarray(x)[None], np.asarray(baseline)[None], models_dir)[0]
