"""Baseline fit (arm M2_Au, frozen) and the six input channels."""

import numpy as np

from ..config import PART_A
from . import ctf_fit as cf
from . import ctf_physics as cp
from . import weighting as ct

OFFSET = PART_A["focus_offset_nm"]


def fit_baseline(y):
    """Two-pass weighted fit. Returns the second FitResult (raw f)."""
    m1 = cf.fit_ctf(y)
    q = cp.band_grid().q
    ring = np.zeros(q.size, bool)
    for q0 in ct.AU_RINGS:
        ring |= np.abs(q - q0) <= ct.AU_HALF_WIDTH
    w = cf.cauchy_weights(m1.residual) * np.where(ring, ct.AU_FACTOR, 1.0)
    return cf.fit_ctf(y, weights=ct.compress(w)[0], initial=m1)


def cell_mean(pixels):
    """[48, 89] mean over the pixels of each cell; the 14 empty cells take their sector neighbours."""
    g = cp.band_grid()
    total = np.bincount(g.cell, weights=pixels, minlength=g.counts.size).reshape(g.counts.shape)
    mean = np.divide(total, g.counts, out=np.zeros_like(total), where=g.counts > 0)
    return cp._fill_empty(mean, g.counts)


def geometry():
    """Channels 3-5: q / 0.52, cos 2phi, sin 2phi at the cell centres."""
    q = cp.Q_STEP * (np.arange(cp.N_RADII) + cp.FIRST_RADIUS + 0.5) / 0.52
    phi = np.radians((np.arange(cp.N_SECTORS) + 0.5) * cp.SECTOR_DEG)
    shape = (cp.N_SECTORS, cp.N_RADII)
    return np.stack([np.broadcast_to(q, shape), np.broadcast_to(np.cos(2 * phi)[:, None], shape),
                     np.broadcast_to(np.sin(2 * phi)[:, None], shape)])


def valid_mask():
    return cp.band_grid().counts > 0


def row(y):
    """(X [6,48,89] float32, baseline [3], flags) for one noisy image."""
    r = fit_baseline(y)
    amp, res = cell_mean(r.log_amp), cell_mean(r.residual)
    x = np.concatenate([np.stack([amp, amp - res, res]), geometry()]).astype(np.float32)
    base = np.array([ct.estimate(r.f, OFFSET), r.u, r.v])
    if not (np.isfinite(x).all() and np.isfinite(base).all()):
        raise ValueError("non-finite estimator output")
    return x, base, dict(converged=bool(r.converged), at_bounds=bool(any(r.at_bounds)))
