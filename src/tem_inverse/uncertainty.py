"""Local uncertainty scales of the P* estimate for one image (research use only).

The image is refitted with the frozen P* objective. At the solution the Gauss-Newton information of
(f, u, v) is formed with the background and ring-contrast coefficients profiled out, using the robust
weights of the final residual. Its inverse is propagated to scales in (f, A, axis).

The scale is a ranking proxy, not a calibrated standard deviation: it describes shot-noise
sensitivity of the model at the fitted point and ignores model error. It was only checked on
simulated gold-on-carbon images at 50, 200 and 1000 counts per pixel and without noise, where it ranked
axis errors well and intervals built from it failed on individual specimens. It does not certify any
single measurement.
"""

from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize

from .part_a import LensEstimate, features, to_physical
from .part_a.refinement import BOUNDS, N_BG, N_GAIN, OFFSET, _geometry, pstar_objective


class Uncertainty(NamedTuple):
    lens: LensEstimate  # the P* estimate
    fuv: np.ndarray  # [3] the same estimate as (f, u, v) in nm
    scale: np.ndarray  # [3] local scales for f (nm), A (nm) and axis (degrees)
    covariance: np.ndarray  # [3, 3] profiled inverse information of (f, u, v), nm^2
    info_map: np.ndarray  # [48, 89, 3] per-cell information for f, u, v; 0 in empty cells
    caution: str  # low-magnitude caution for the axis


def _refit(x0, baseline):
    """The P* refit of pstar_fit, keeping the nuisance coefficients. Returns theta (22 values)."""
    theta0 = np.r_[baseline[0] - OFFSET, baseline[1:], np.zeros(N_BG), np.ones(N_GAIN)]
    theta0[:3] = np.clip(theta0[:3], [b[0] for b in BOUNDS[:3]], [b[1] for b in BOUNDS[:3]])
    return minimize(
        pstar_objective, theta0, args=(np.asarray(x0, float),), jac=True, method="L-BFGS-B",
        bounds=BOUNDS, options=dict(maxiter=300, ftol=1e-10),
    ).x  # fmt: skip


def _response(theta, g):
    """(model, derivative with respect to f, u, v, derivative with respect to the nuisance terms)."""
    f, u, v = theta[:3]
    phase = g["ph"] * (f + u * g["c2"] + v * g["s2"]) + g["q4"]
    sig = 1 / (1 + np.exp(-(g["gain"] @ theta[3 + N_BG :])))
    m = 0.98 * sig
    cos = np.cos(phase)
    den = 1 - m * cos
    d = 0.5 * m * np.sin(phase) / den * g["ph"]
    dc = -0.5 * cos / den * m * (1 - sig)
    mu = g["bg"] @ theta[3 : 3 + N_BG] + g["pool"] @ (0.5 * np.log(den))
    j = g["pool"] @ np.c_[d, d * g["c2"], d * g["s2"]]
    nuisance = np.c_[g["bg"], g["pool"] @ (dc[:, None] * g["gain"])]
    return mu, j, nuisance


def _profile(j, nuisance, w):
    """(covariance, per-cell squares of the residualised derivatives) after profiling the nuisance."""
    sw = np.sqrt(w)[:, None]
    n = sw * nuisance
    r = sw * j - n @ np.linalg.lstsq(n, sw * j, rcond=1e-10)[0]
    return np.linalg.inv(r.T @ r), r**2


def propagate(covariance, fuv):
    """Scales (f nm, A nm, axis degrees) of a covariance of (f, u, v) at the estimate fuv."""
    _, u, v = fuv
    a = np.hypot(u, v)
    r, t = (u / a, v / a) if a else (1.0, 0.0)
    h = (90 / np.pi) / max(0.01, a)
    d = np.array([[1.0, 0.0, 0.0], [0.0, r, t], [0.0, -t * h, r * h]])
    return np.sqrt(np.diag(d @ covariance @ d.T))


def caution(amplitude):
    """Advice on the axis for a predicted astigmatism amplitude in nm."""
    if amplitude == 0:
        return "Suppress direction. Zero predicted magnitude makes the axis undefined."
    if amplitude < 3:
        return "Weak axis. Predicted magnitude below 3 nm amplifies directional error."
    return "No low-magnitude flag. Shared model errors can still affect all three estimates."


def estimate_uncertainty(image):
    """Refit one 224 x 224 image with P* and return its local scales, information map and caution."""
    x, baseline = features(image)
    theta = _refit(x[0], baseline.astype(float))
    fuv = np.r_[np.clip(theta[0] + OFFSET, -150, -20), theta[1:3]]
    g = _geometry()
    mu, j, nuisance = _response(theta, g)
    e = x[0].ravel()[g["full"]].astype(float) - mu
    covariance, cells = _profile(j, nuisance, g["w"] * g["n"] / (1 + e**2 / g["sig2"]))
    info = np.zeros((x[0].size, 3))
    info[g["full"]] = cells
    lens = to_physical(*fuv)
    return Uncertainty(
        lens,
        fuv,
        propagate(covariance, fuv),
        covariance,
        info.reshape(*x[0].shape, 3),
        caution(lens.astigmatism_nm),
    )
