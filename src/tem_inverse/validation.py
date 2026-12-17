"""Format checks for predictions.csv. Nothing is repaired: every problem is reported."""

import math

from .config import PART_A, PART_B
from .io import COLUMNS
from .scoring import axis_difference

EXPECTED = {"ctf": 60, "diffraction": 32}
PARTS = {"a": ("ctf",), "b": ("diffraction",), "all": ("ctf", "diffraction")}


def _number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return math.nan
    return value


def _row_problem(row, part):
    if part == "ctf":
        f, a, axis = (_number(row[key]) for key in COLUMNS[1:4])
        f_low, f_high = PART_A["range_defocus_nm"]
        a_low, a_high = PART_A["range_astigmatism_nm"]
        if not (f_low <= f <= f_high and a_low <= a <= a_high and 0 <= axis < 180):
            return "lens values missing, not finite or outside the stated ranges"
        if row["specimen"] != "" or row["a_A"] != "":
            return "specimen and a_A must be blank"
    else:
        a = _number(row["a_A"])
        if row["specimen"] not in PART_B["specimens"]:
            return f"unknown specimen {row['specimen']!r}"
        if not (math.isfinite(a) and a > 0):
            return "a_A must be finite and positive"
        if any(row[key] != "" for key in COLUMNS[1:4]):
            return "lens values must be blank"
    return None


def problems(rows, cases, parts=("ctf", "diffraction")):
    """List of problems with prediction rows, judged against the organizer's cases.csv."""
    cases = [c for c in cases if c["part"] in parts]
    found = []
    for part in parts:
        count = sum(c["part"] == part for c in cases)
        if count != EXPECTED[part]:
            found.append(f"cases.csv has {count} {part} cases, expected {EXPECTED[part]}")
    ids = [r.get("case") for r in rows]
    if len(set(ids)) != len(ids):
        found.append("duplicate case IDs")
    if ids != [c["case"] for c in cases]:
        found.append("case IDs are missing, unknown or not in the organizer's order")
    part_of = {c["case"]: c["part"] for c in cases}
    for row in rows:
        if tuple(row) != COLUMNS:
            found.append(f"{row.get('case')}: columns must be {','.join(COLUMNS)}")
        elif row["case"] in part_of and (problem := _row_problem(row, part_of[row["case"]])):
            found.append(f"{row['case']}: {problem}")
    return found


def largest_differences(rows, reference):
    """Largest absolute difference per column. Labels must agree and blanks must match blanks."""
    if [r["case"] for r in rows] != [r["case"] for r in reference]:
        raise ValueError("the two files list different cases")
    worst = dict.fromkeys(("defocus_nm", "astigmatism_nm", "astigmatism_deg", "a_A"), 0.0)
    for new, old in zip(rows, reference, strict=True):
        if new["specimen"] != old["specimen"]:
            raise ValueError(f"{new['case']}: specimen {new['specimen']!r} differs from {old['specimen']!r}")
        for key in worst:
            if (new[key] == "") != (old[key] == ""):
                raise ValueError(f"{new['case']}: {key} is blank in one file only")
            if new[key] != "":
                a, b = float(new[key]), float(old[key])
                if not (math.isfinite(a) and math.isfinite(b)):
                    raise ValueError(f"{new['case']}: {key} is not finite")
                d = axis_difference(a, b) if key == "astigmatism_deg" else a - b
                worst[key] = max(worst[key], abs(d))
    return worst
