"""CTF fitter for PA-01: contract-v1 spectrum, grid search, SLSQP refinement (raw, uncalibrated)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.optimize import minimize
from scipy.signal.windows import tukey

VOLTAGE_V = 200e3
WAVELENGTH_A = 12.2643 / np.sqrt(VOLTAGE_V * (1 + 0.978476e-6 * VOLTAGE_V))
CS_A = 1.2e7
SHAPE = (224, 224)
PIXEL_A = 200 / 224
DETREND = 4  # polynomial terms {1, q, q^2, q^3}
F_BOUNDS = (-150.0, -20.0)
A_MAX = 40.0
N_SECTORS = 48
D_GRID = np.arange(-190, 21)


@dataclass(frozen=True, eq=False)
class FitResult:
    """Outcome of one fit. Estimates are raw: no focus offset is applied."""

    f: float
    u: float
    v: float
    astig: float  # A in nm
    axis_deg: float  # in [0, 180)
    rho: float
    log_amp: np.ndarray  # L before unit normalisation
    amplitude: float
    residual: np.ndarray
    starts: np.ndarray  # (n, 3) grid starts as (f, u, v)
    converged: bool  # SLSQP flag of the winning start
    starts_converged: tuple[bool, ...]
    at_bounds: tuple[bool, bool, bool]  # f at lower bound, f at upper bound, disk edge
    runner_up_rho: float  # best rho among the other starts (nan if none)


@cache
def mask() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (i, j, q, phi): 16,620 half-plane points, ascending (i, j), i = row frequency."""
    ii, jj = np.meshgrid(np.arange(0, 112), np.arange(-111, 112), indexing="ij")
    r2 = ii**2 + jj**2
    keep = (r2 >= 225) & (r2 < 10816) & ((ii > 0) | ((ii == 0) & (jj > 0)))
    i, j = ii[keep], jj[keep]
    q = 0.005 * np.sqrt(i**2 + j**2)
    phi = np.mod(np.arctan2(i, j), np.pi)
    for shared in (i, j, q, phi):
        shared.setflags(write=False)
    return i, j, q, phi


def psi(q, phi, f, u, v):
    """Twice the CTF phase, 2*chi, with f, u, v in nm and q in 1/A."""
    lam = WAVELENGTH_A
    fphi = f + u * np.cos(2 * phi) + v * np.sin(2 * phi)
    return 20 * np.pi * lam * q**2 * fphi + np.pi * CS_A * lam**3 * q**4


def window() -> np.ndarray:
    """Separable Tukey taper 0.18 over the 224 x 224 image."""
    w = tukey(SHAPE[0], 0.18)
    return np.outer(w, w)


@cache
def _basis() -> np.ndarray:
    basis = np.vander(mask()[2], DETREND, increasing=True)
    basis.setflags(write=False)
    return basis


def _poly_fit(values: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    """Weighted least-squares polynomial trend of values (QR of sqrt(w) B)."""
    b = _basis()
    sw = np.ones(len(values)) if weights is None else np.sqrt(weights)
    qm, rm = np.linalg.qr(sw[:, None] * b)
    return b @ np.linalg.solve(rm, qm.T @ (sw * values))


def detrend(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Remove the weighted least-squares {1, q, q^2, q^3} trend."""
    return values - _poly_fit(values, weights)


def spectrum(image: np.ndarray) -> np.ndarray:
    """Raw masked log amplitude of the mean-subtracted, windowed image."""
    y = np.asarray(image, dtype=np.float64)
    if y.shape != SHAPE or not np.isfinite(y).all() or np.ptp(y) <= 0 or y.mean() <= 0:
        raise ValueError(f"image must be {SHAPE}, finite, nonconstant and of positive mean")
    x = (y / y.mean() - 1.0) * window()
    i, j, _, _ = mask()
    amp = np.abs(np.fft.fft2(x))[i % SHAPE[0], j % SHAPE[1]]
    eps = max(1e-8 * amp.mean(), 1e-14)
    return np.log(amp + eps)


def _check_weights(weights) -> np.ndarray | None:
    if weights is None:
        return None
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (16620,) or not np.all(np.isfinite(w)) or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be finite, non-negative, not all zero, shape (16620,)")
    # four trend terms and three lens parameters leave nothing to fit below eight radii
    if np.unique(mask()[2][w > 0]).size < 8:
        raise ValueError("weights must cover at least eight distinct radii")
    phi = mask()[3][w > 0]
    angular = np.stack([np.ones_like(phi), np.cos(2 * phi), np.sin(2 * phi)], axis=1)
    if np.linalg.matrix_rank(angular, tol=1e-6 * np.sqrt(phi.size)) < 3:
        raise ValueError("weights must cover at least three directions to fix f, u and v")
    return w


def make_objective(log_amp: np.ndarray, weights: np.ndarray | None = None):
    """Return fun(x=(f,u,v)) -> (rho, grad) for the weighted template correlation.

    The gradient needs data free of the weighted trend, so log_amp is detrended here. That changes
    nothing for the L of fit_ctf.
    """
    log_amp = detrend(log_amp, weights)
    _, _, q, phi = mask()
    b = _basis()
    w = np.ones(q.size) if weights is None else weights
    sw = np.sqrt(w)
    qm, rm = np.linalg.qr(sw[:, None] * b)
    c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
    k = 20 * np.pi * WAVELENGTH_A * q**2
    ln = np.sqrt(np.sum(w * log_amp**2))
    if ln <= 1e-9 * np.sqrt(w.sum()):  # L is in log units, clipped at 2.5
        raise ValueError("the weights leave no signal after detrending")

    def fun(x):
        p = psi(q, phi, *x)
        g = -np.cos(p)
        h = g - b @ np.linalg.solve(rm, qm.T @ (sw * g))
        hn = np.sqrt(np.sum(w * h**2))
        rho = np.sum(w * log_amp * h) / (ln * hn)
        wt = w * (log_amp - rho * ln / hn * h) * np.sin(p) * k / (ln * hn)
        return rho, np.array([wt.sum(), (wt * c2).sum(), (wt * s2).sum()])

    return fun


@cache
def _cos_matrix() -> np.ndarray:
    """-cos(2 chi) templates for d = -190..20 nm (211 x 16620, ~28 MB), built lazily."""
    q = mask()[2]
    lam = WAVELENGTH_A
    ph = 20 * np.pi * lam * q**2 * D_GRID[:, None] + np.pi * CS_A * lam**3 * q**4
    return -np.cos(ph)


def grid_triples() -> np.ndarray:
    """The 6,698 (f, u, v) grid triples: 34 means x 197 points of the 5 nm (u, v) grid."""
    fs = np.append(np.arange(-150, -21, 4), -20).astype(float)
    uv = np.arange(-40, 41, 5)
    uu, vv = np.meshgrid(uv, uv, indexing="ij")
    ok = uu**2 + vv**2 <= 1600
    pts = np.stack([uu[ok], vv[ok]], axis=1).astype(float)
    return np.array([[f, u, v] for f in fs for u, v in pts])


def _grid_starts(l1: np.ndarray) -> np.ndarray:
    """Up to three seeds more than 12 nm apart, ranked by the sector-summed template score."""
    phi = mask()[3]
    sector = np.minimum((phi / (np.pi / N_SECTORS)).astype(int), N_SECTORS - 1)
    z = l1 / np.linalg.norm(l1)
    onehot = np.zeros((phi.size, N_SECTORS))
    onehot[np.arange(phi.size), sector] = 1.0
    t = (_cos_matrix() * z) @ onehot  # (211, 48)
    centre = (np.arange(N_SECTORS) + 0.5) * np.pi / N_SECTORS
    trip = grid_triples()
    d = np.round(
        trip[:, :1] + trip[:, 1:2] * np.cos(2 * centre) + trip[:, 2:3] * np.sin(2 * centre)
    ).astype(int)
    score = t[d - D_GRID[0], np.arange(N_SECTORS)].sum(axis=1)
    picked: list[np.ndarray] = []
    for k in np.argsort(-score, kind="stable"):
        if all(np.linalg.norm(trip[k] - p) > 12 for p in picked):
            picked.append(trip[k])
            if len(picked) == 3:
                break
    return np.array(picked)


def _project(x: np.ndarray) -> np.ndarray:
    x = np.array(x, dtype=float)
    x[0] = np.clip(x[0], *F_BOUNDS)
    n = np.hypot(x[1], x[2])
    if n > A_MAX:
        x[1:] *= A_MAX / n
    return x


def _refine(fun, x0: np.ndarray) -> tuple[np.ndarray, float, bool]:
    res = minimize(
        lambda x: tuple(-t for t in fun(x)),
        x0,
        jac=True,
        method="SLSQP",
        bounds=[F_BOUNDS, (None, None), (None, None)],
        constraints=[
            {
                "type": "ineq",
                "fun": lambda x: 1 - (x[1] ** 2 + x[2] ** 2) / A_MAX**2,
                "jac": lambda x: np.array([0.0, -2 * x[1], -2 * x[2]]) / A_MAX**2,
            }
        ],
        options={"ftol": 1e-9, "maxiter": 70},
    )
    x = _project(res.x)
    return x, float(fun(x)[0]), bool(res.success)


def fit_ctf(image, weights=None, initial: FitResult | None = None) -> FitResult:
    """Fit (f, u, v). Grid starts are unweighted; weights enter detrend, projection and rho."""
    w = _check_weights(weights)
    raw = spectrum(image)
    clipped = np.clip(detrend(raw), -2.5, 2.5)
    lg = detrend(clipped, w)
    starts = initial.starts if initial is not None else _grid_starts(detrend(clipped))
    fun = make_objective(lg, w)
    fits = [_refine(fun, s) for s in starts]
    order = np.argsort([-f[1] for f in fits], kind="stable")
    x, rho, ok = fits[order[0]]
    runner = fits[order[1]][1] if len(fits) > 1 else float("nan")

    _, _, q, phi = mask()
    wt = np.ones(q.size) if w is None else w
    h = detrend(-np.cos(psi(q, phi, *x)), w)
    amp = float(np.sum(wt * lg * h) / np.sum(wt * h**2))
    a = float(np.hypot(x[1], x[2]))
    return FitResult(
        f=float(x[0]),
        u=float(x[1]),
        v=float(x[2]),
        astig=a,
        axis_deg=float(np.degrees(0.5 * np.arctan2(x[2], x[1])) % 180.0),
        rho=rho,
        log_amp=lg,
        amplitude=amp,
        residual=lg - amp * h,
        starts=np.array(starts),
        converged=ok,
        starts_converged=tuple(f[2] for f in fits),
        at_bounds=(
            bool(x[0] <= F_BOUNDS[0] + 1e-6),
            bool(x[0] >= F_BOUNDS[1] - 1e-6),
            bool(a >= A_MAX - 1e-6),
        ),
        runner_up_rho=float(runner),
    )


def cauchy_weights(residual: np.ndarray) -> np.ndarray:
    """Raw Cauchy weights 1/(1+(r/(2.385 s))^2), s = 1.4826 MAD (ones when s = 0)."""
    r = np.asarray(residual, dtype=np.float64)
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    if s == 0:
        return np.ones_like(r)
    return 1.0 / (1.0 + (r / (2.385 * s)) ** 2)
