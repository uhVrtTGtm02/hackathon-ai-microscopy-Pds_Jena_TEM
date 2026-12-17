"""Challenge 3 case score, written from the published formula.

Credit: TEM-view hackathon kit, challenges/03-analysis-ground-truth/score_analysis.py.
Lens case: 100 g(df, 5 nm) g(dA, 3 nm) axis factor, with g(e, t) = exp(-(e / t)^2). The axis factor is
(1 - w) + w g(d, 10 degrees), w = min(1, true astigmatism / 3 nm), d the axial difference modulo 180 degrees.
Diffraction case: 50 for the right specimen plus 50 g(da, 0.02 angstrom).
"""

import math

NOMINAL_A = {"au": 4.078, "si": 5.431, "sto": 3.905}  # angstrom, the lookup control of the validation


def g(error, tolerance):
    return math.exp(-((error / tolerance) ** 2))


def axis_difference(a, b):
    """Signed difference of two axes in degrees, from -90 to 90: an axis repeats every 180 degrees."""
    return (a - b + 90) % 180 - 90


def _number(mapping, key):
    try:
        return float(mapping.get(key, ""))
    except (TypeError, ValueError):
        return None


def _lattice_score(pred, truth):
    right = 50.0 if (pred.get("specimen") or "").strip().lower() == truth["specimen"] else 0.0
    a = _number(pred, "a_A")
    return right + (50 * g(a - float(truth["a_A"]), 0.02) if a is not None else 0)


def _lens_score(pred, truth):
    f, a, axis = (_number(pred, key) for key in ("defocus_nm", "astigmatism_nm", "astigmatism_deg"))
    if f is None or a is None:
        return 0.0
    f0, a0, axis0 = (float(truth[key]) for key in ("defocus_nm", "astigmatism_nm", "astigmatism_deg"))
    score = g(f - f0, 5) * g(a - a0, 3)
    weight = min(1.0, a0 / 3)
    if axis is None:
        return 100 * score * (1 - weight)
    return 100 * score * ((1 - weight) + weight * g(axis_difference(axis, axis0), 10))


def case_score(pred, truth):
    """Score of one case. pred and truth are mappings of strings or numbers; pred None scores 0."""
    if pred is None:
        return 0.0
    return _lattice_score(pred, truth) if truth.get("specimen") else _lens_score(pred, truth)
