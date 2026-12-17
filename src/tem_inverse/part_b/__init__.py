"""Part B: material and cubic lattice parameter from one diffraction pattern."""

import math

import numpy as np

from ..config import PART_B
from . import diffraction, templates

__all__ = ["check_pattern", "estimate", "templates"]


def check_pattern(pattern):
    """The pattern in double precision, or ValueError if the estimator cannot use it."""
    pattern = np.asarray(pattern)
    if pattern.dtype.kind not in "iuf":
        raise ValueError(f"pattern must hold real numbers, got {pattern.dtype}")
    pattern = pattern.astype(float)
    if pattern.shape != tuple(PART_B["pattern_shape"]):
        raise ValueError(f"pattern must have shape {tuple(PART_B['pattern_shape'])}, got {pattern.shape}")
    if not np.isfinite(pattern).all():
        raise ValueError("pattern contains non-finite values")
    if pattern.min() < 0 or pattern.min() == pattern.max():
        raise ValueError("pattern must be non-negative and not constant")
    return pattern


def estimate(pattern, camera_length_mm, k_per_px_invA, kV=200):
    """Every field returned by the frozen estimator. 'specimen' and 'a_A' are the submission values.

    Raises ValueError when neither the template fit nor the geometry gives a usable answer, so a
    missing result can never be exported as a number.
    """
    pattern = check_pattern(pattern)
    if float(kV) != PART_B["kV"]:
        raise ValueError(f"kV must be {PART_B['kV']}, got {kV}")
    if float(camera_length_mm) not in PART_B["camera_lengths_mm"]:
        raise ValueError(f"no template for camera length {camera_length_mm} mm")
    if not math.isfinite(float(k_per_px_invA)):
        raise ValueError("k_per_px_invA must be finite")
    if not diffraction.TEMPLATES:
        raise RuntimeError("no templates loaded: call part_b.templates.load(directory) first")
    result = diffraction.analyse(
        pattern, {"camera_length_mm": int(float(camera_length_mm)), "k_per_px_invA": float(k_per_px_invA)}
    )
    if result["specimen"] not in PART_B["specimens"] or not np.isfinite(result["a_A"]):
        raise ValueError("unresolved pattern: no finite lattice parameter")
    return {**result, "a_A": float(result["a_A"])}
