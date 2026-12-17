"""Frozen weight compression and focus calibration for the robust CTF fit.

Copied without numerical change from the research module contract.py. Only the
parts that inference uses are kept.
"""

import numpy as np

from . import ctf_physics as cp

F_RANGE = (-150.0, -20.0)
AU_RINGS, AU_HALF_WIDTH, AU_FACTOR = (0.4246, 0.4904), 0.01, 0.3
CLIP = (0.2, 2.0)


def _clip_lift(x):
    """The clip and one-pass sector lift of ctf_physics.compress_weights, without the median."""
    clipped = np.clip(x, *CLIP)
    sector = cp.band_grid().sector
    mean = np.bincount(sector, clipped) / np.bincount(sector)
    return clipped * np.maximum(1.0, 0.5 * clipped.mean() / mean)[sector]


def compress(weights):
    """C with ruling U3. Returns (weights, rule, fraction of zero weights)."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or not np.all(np.isfinite(weights)) or weights.min() < 0:
        raise ValueError("weights must be one finite, non-negative pixel array")
    zero_fraction = float(np.mean(weights == 0))
    if np.median(weights) > 0:
        return cp.compress_weights(weights), "median", zero_fraction
    positive = weights[weights > 0]
    if positive.size == 0:
        return _clip_lift(np.ones_like(weights)), "uniform", zero_fraction
    return _clip_lift(weights / np.median(positive)), "positive_median", zero_fraction


def estimate(f_fit, offset):
    return float(np.clip(f_fit + offset, *F_RANGE))
