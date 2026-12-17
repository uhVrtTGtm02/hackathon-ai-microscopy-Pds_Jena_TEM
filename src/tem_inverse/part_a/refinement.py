"""P*: joint robust refinement of the optics, background and ring contrast.

Copied without numerical change from the research module comparators.py. The training
and batch helpers of that module are left out because inference does not use them.
"""

from functools import cache

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

VOLTS, CS = 200e3, 1.2e7
LAMBDA = 12.2643 / np.sqrt(VOLTS * (1 + 0.978476e-6 * VOLTS))
Q_STEP, N_SECTORS, N_RADII, FIRST_RADIUS, SECTOR_DEG = 0.005, 48, 89, 15, 3.75
Q_LO, Q_HI = Q_STEP * FIRST_RADIUS, Q_STEP * 104
N_BG, N_GAIN, OFFSET = 12, 7, 1.15
PHASE = 20 * np.pi * LAMBDA
QUARTIC = np.pi * CS * LAMBDA**3
SCALE_S2 = 2.385**2 * 0.41
RING_Q, RING_HALF, RING_W = (0.4246, 0.4904), 0.0125, 0.3
BOUNDS = [(-152, -18), (-41, 41), (-41, 41)] + [(-12, 12)] * N_BG + [(-5, 5)] * N_GAIN


def _basis(q, n):
    """Clamped cubic B-spline basis [len(q), n] with uniform knots over the band."""
    knots = np.r_[[Q_LO] * 3, np.linspace(Q_LO, Q_HI, n - 2), [Q_HI] * 3]
    return np.stack([BSpline(knots, np.eye(n)[k], 3, extrapolate=True)(q) for k in range(n)], 1)


@cache
def _geometry():
    """Pixel and cell bookkeeping of the 16,620-pixel band (read-only, cached)."""
    ii, jj = np.meshgrid(np.arange(104), np.arange(-103, 104), indexing="ij")
    r2 = ii**2 + jj**2
    keep = (r2 >= 225) & (r2 < 10816) & ((ii > 0) | ((ii == 0) & (jj > 0)))
    i, j = ii[keep], jj[keep]
    rad = np.sqrt((i**2 + j**2).astype(float))
    phi = np.arctan2(i, j)
    sector = np.floor(np.degrees(phi) / SECTOR_DEG + 1e-9).astype(int)
    cell = sector * N_RADII + np.floor(rad).astype(int) - FIRST_RADIUS
    counts = np.bincount(cell, minlength=N_SECTORS * N_RADII)
    full = np.flatnonzero(counts)  # non-empty cells, ascending flat index
    row = np.full(counts.size, -1)
    row[full] = np.arange(full.size)
    n_c = counts[full].astype(float)
    pool = csr_matrix(
        (1 / n_c[row[cell]], (row[cell], np.arange(cell.size))), shape=(full.size, cell.size)
    )
    q_pix = Q_STEP * rad
    q_cell = Q_STEP * (full % N_RADII + FIRST_RADIUS + 0.5)
    ring = np.zeros(full.size, bool)
    for r in RING_Q:
        ring |= np.abs(q_cell - r) <= RING_HALF
    return dict(
        full=full, n=n_c, pool=pool, q=q_pix, ph=PHASE * q_pix**2, q4=QUARTIC * q_pix**4,
        c2=np.cos(2 * phi), s2=np.sin(2 * phi), gain=_basis(q_pix, N_GAIN),
        bg=_basis(q_cell, N_BG), w=np.where(ring, RING_W, 1.0), sig2=SCALE_S2 / n_c,
    )  # fmt: skip


def pstar_objective(theta, x0, g=None):
    """(loss, gradient) of the robust model for theta = (f, u, v, 12 background, 7 gain)."""
    g = g or _geometry()
    f, u, v = theta[:3]
    b, c = theta[3 : 3 + N_BG], theta[3 + N_BG :]
    psi = g["ph"] * (f + u * g["c2"] + v * g["s2"]) + g["q4"]
    cos, sin = np.cos(psi), np.sin(psi)
    sig = 1 / (1 + np.exp(-(g["gain"] @ c)))
    m = 0.98 * sig
    den = 1 - m * cos
    e = x0.ravel()[g["full"]] - g["bg"] @ b - g["pool"] @ (0.5 * np.log(den))
    loss = np.sum(g["w"] * g["n"] * 0.5 * g["sig2"] * np.log1p(e**2 / g["sig2"]))
    r = g["w"] * g["n"] * e / (1 + e**2 / g["sig2"])  # dloss/de
    gp = -(g["pool"].T @ r)  # dloss/dt per pixel, t = 0.5 ln den
    dpsi = gp * 0.5 * m * sin / den * g["ph"]
    dm = gp * -0.5 * cos / den * 0.98 * sig * (1 - sig)
    grad = np.r_[dpsi.sum(), (dpsi * g["c2"]).sum(), (dpsi * g["s2"]).sum(), -g["bg"].T @ r,
                 g["gain"].T @ dm]  # fmt: skip
    return loss, grad


def pstar_fit(x0, baseline):
    """Robust refit of one image. x0 [48, 89] is channel 0; returns final (f, u, v) in nm."""
    theta0 = np.r_[baseline[0] - OFFSET, baseline[1], baseline[2], np.zeros(N_BG), np.ones(N_GAIN)]
    theta0[:3] = np.clip(theta0[:3], [b[0] for b in BOUNDS[:3]], [b[1] for b in BOUNDS[:3]])
    res = minimize(
        pstar_objective, theta0, args=(np.asarray(x0, float),), jac=True, method="L-BFGS-B",
        bounds=BOUNDS, options=dict(maxiter=300, ftol=1e-10),
    )  # fmt: skip
    return np.array([np.clip(res.x[0] + OFFSET, -150, -20), res.x[1], res.x[2]])
