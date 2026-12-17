"""Part A: defocus and twofold astigmatism from one TEM image."""

from typing import NamedTuple

import numpy as np

from ..config import PART_A
from .estimator import row
from .refinement import pstar_fit


class LensEstimate(NamedTuple):
    defocus_nm: float  # mean defocus, negative for underfocus
    astigmatism_nm: float  # half the difference between the two principal defoci
    astigmatism_deg: float  # direction where the defocus is mean + amplitude, in [0, 180)


def to_physical(f, u, v):
    """(f, u, v) with u = A cos 2theta and v = A sin 2theta to defocus, amplitude and axis."""
    axis = np.rad2deg(np.arctan2(v, u)) / 2 % 180 % 180  # the first modulo can round up to 180.0
    return LensEstimate(float(f), float(np.hypot(u, v)), float(axis))


def check_image(image):
    """The image as an array, or ValueError if the estimator cannot use it."""
    image = np.asarray(image)
    if image.shape != tuple(PART_A["image_shape"]):
        raise ValueError(f"image must have shape {tuple(PART_A['image_shape'])}, got {image.shape}")
    if image.dtype.kind not in "iuf":
        raise ValueError(f"image must hold real numbers, got {image.dtype}")
    if not np.isfinite(image).all():
        raise ValueError("image contains non-finite values")
    if image.min() < 0 or image.min() == image.max():
        raise ValueError("image must be non-negative and not constant")
    return image


def check_optics(kV, Cs_mm, pixel_A):
    """The fit is calibrated for one voltage, spherical aberration and pixel size only."""
    for name, value in [("kV", kV), ("Cs_mm", Cs_mm), ("pixel_A", pixel_A)]:
        if not abs(float(value) - PART_A[name]) <= PART_A["calibration_tolerance"]:
            raise ValueError(f"{name} must be {PART_A[name]}, got {value}")


def features(image):
    """(X [6, 48, 89], robust-fit (f, u, v)) in float32, the frozen interface between the two fits."""
    x, baseline, _ = row(check_image(image))
    return x, baseline.astype(np.float32)


def estimate(image):
    """Joint CTF refinement (P*) of one 224 x 224 image. The focus offset is applied once, inside."""
    x, baseline = features(image)
    return to_physical(*pstar_fit(x[0], baseline.astype(float)))


def estimate_robust(image):
    """The robust fit (M1) that P* starts from. Used for comparison, not for the submission."""
    return to_physical(*features(image)[1].astype(float))
