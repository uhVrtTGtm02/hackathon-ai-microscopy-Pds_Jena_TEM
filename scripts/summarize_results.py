"""Recompute the local validation results from results/metrics and print them as Markdown tables.

python scripts/summarize_results.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from tem_inverse.config import PART_A
from tem_inverse.scoring import NOMINAL_A, axis_difference, case_score

METRICS = Path(__file__).resolve().parents[1] / "results" / "metrics"
SEED, RESAMPLES = 20261612, 10_000
LARGE_ERROR = 0.02  # angstrom
METHODS = {"M0": "M0", "C": "direct CNN", "M1": "M1", "M6": "M6", "Pstar": "P*", "Guard": "Guard",
           "RawRing": "raw rings"}  # fmt: skip
DOSES = {50: "50", 200: "200", 1000: "1000", 0: "noise-free"}
HEATED_ABOVE_K = 300


def _lens(row, prefix=""):
    names = ("f", "A", "phi")
    keys = ("defocus_nm", "astigmatism_nm", "astigmatism_deg")
    return {key: row[prefix + name] for key, name in zip(keys, names, strict=True)}


def load_part_a():
    """The 1792 local validation rows with the score recomputed and the three errors added."""
    a = pd.read_csv(METRICS / "part_a_local_validation.csv")
    a["score"] = [case_score(_lens(r), _lens(r, "true_")) for r in a.to_dict("records")]
    a["f_error"] = (a.f - a.true_f).abs()
    a["A_error"] = (a.A - a.true_A).abs()
    a["axis_error"] = axis_difference(a.phi, a.true_phi).abs()
    return a


def part_a_scores(a):
    """Mean score per method (rows) and dose (columns), with the mean over all doses last."""
    table = a.pivot_table(index="method", columns="dose", values="score")[list(DOSES)]
    table["All"] = a.groupby("method").score.mean()
    return table.loc[list(METHODS)].rename(index=METHODS, columns=DOSES)


def part_a_errors(a):
    """Mean absolute error of defocus, astigmatism amplitude (nm) and axis (degrees) per method."""
    table = a.groupby("method")[["f_error", "A_error", "axis_error"]].mean()
    return table.loc[list(METHODS)].rename(index=METHODS)


def corrected_reference(a):
    """(mean score, defocus MAE) of the organizer fit with the focus offset of M1 and P* added."""
    m0 = a[a.method == "M0"].assign(f=lambda t: t.f + PART_A["focus_offset_nm"])
    scores = [case_score(_lens(r), _lens(r, "true_")) for r in m0.to_dict("records")]
    return float(np.mean(scores)), float((m0.f - m0.true_f).abs().mean())


def paired_difference(a, first, second):
    """(mean, low, high): first minus second by layout, 95% percentile bootstrap of whole layouts."""
    score = a.pivot_table(index=["layout", "case"], columns="method", values="score")
    by_layout = (score[first] - score[second]).groupby("layout").mean().to_numpy()
    draws = np.random.default_rng(SEED).choice(by_layout, size=(RESAMPLES, len(by_layout))).mean(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(by_layout.mean()), float(low), float(high)


def _lattice(b):
    """Score, lookup score and absolute lattice error recomputed for Part B rows."""
    rows = b.to_dict("records")
    truth = [{"specimen": r["material"], "a_A": r["a_true"]} for r in rows]
    fit = [{"specimen": r["specimen"], "a_A": r["a_A"]} for r in rows]
    lookup = [{"specimen": r["specimen"], "a_A": NOMINAL_A[r["specimen"]]} for r in rows]
    return b.assign(
        score=[case_score(p, t) for p, t in zip(fit, truth, strict=True)],
        lookup_score=[case_score(p, t) for p, t in zip(lookup, truth, strict=True)],
        absolute=(b.a_A - b.a_true).abs(),
    )


def load_part_b(name):
    return _lattice(pd.read_csv(METRICS / name, dtype={"dose": str}))


def _group_summary(b):
    large = b.absolute >= LARGE_ERROR
    return {
        "N": len(b), "MAE": b.absolute.mean(), "score": b.score.mean(), "lookup score": b.lookup_score.mean(),
        "warned": int(b.review.sum()), "large errors": int(large.sum()),
        "large and unflagged": int((large & ~b.review).sum()),
    }  # fmt: skip


def part_b_summary(b):
    """Headline numbers of the changed-field panel."""
    return {**_group_summary(b), "labels correct": int((b.specimen == b.material).sum())}


def _summary_table(groups):
    return pd.DataFrame.from_dict({name: _group_summary(g) for name, g in groups}, orient="index")


def part_b_by_camera(b):
    return _summary_table(b.groupby("L"))


def retention_curve(error, ranking, fractions):
    """Mean error of the fraction of cases with the smallest ranking value, for each fraction."""
    order = np.argsort(np.asarray(ranking), kind="stable")
    error = np.asarray(error)[order]
    return np.array([error[: round(f * len(error))].mean() for f in fractions])


def load_uncertainty():
    """The 256 P* rows with their uncertainty scales and the absolute axis error added."""
    u = pd.read_csv(METRICS / "part_a_uncertainty.csv")
    u["axis_error"] = axis_difference(u.phi, u.true_phi).abs()
    return u


def uncertainty_summary(u):
    """Axis MAE over all cases, the most confident half by information scale, and by inverse amplitude."""
    half = [0.5]
    return {
        "all": float(u.axis_error.mean()),
        "information half": float(retention_curve(u.axis_error, u.axis_scale, half)[0]),
        "inverse amplitude half": float(retention_curve(u.axis_error, -u.A, half)[0]),
    }


def thermal_summary(t):
    """Heated rows by material, with the totals last. Room controls are the rows at 293 K."""
    heated = t[t.setK > HEATED_ABOVE_K]
    table = _summary_table([*heated.groupby("material"), ("all heated", heated)])
    return table.rename(columns={"MAE": "edge MAE"})


def markdown(table, digits=2, index_name=""):
    """A DataFrame as a pipe table. Integers stay integers. Floats get digits decimals, or the
    decimals of their column when digits is a dict."""
    head = [index_name, *map(str, table.columns)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, *values in table.itertuples():
        places = [digits.get(c, 2) if isinstance(digits, dict) else digits for c in table.columns]
        cells = [_cell(v, p) for v, p in zip(values, places, strict=True)]
        lines.append("| " + " | ".join([str(name), *cells]) + " |")
    return "\n".join(lines)


def _cell(value, digits):
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _interval(name, result):
    mean, low, high = result
    return f"{name}: {mean:+.3f} [{low:.3f}, {high:.3f}]"


def main():
    a = load_part_a()
    print("## Part A score by method and dose (counts per pixel)\n")
    print(markdown(part_a_scores(a), 2, "method"))
    print("\n## Part A mean absolute error\n")
    errors = part_a_errors(a).rename(
        columns={"f_error": "f (nm)", "A_error": "A (nm)", "axis_error": "axis (deg)"}
    )
    print(markdown(errors, 3, "method"))
    score, f_error = corrected_reference(a)
    print(f"\nM0 with our defocus correction added: score {score:.2f}, f {f_error:.3f} nm")
    print("\n## Paired score difference, 95% bootstrap of eight layouts\n")
    print(_interval("P* minus M6", paired_difference(a, "Pstar", "M6")))
    print(_interval("P* minus M1", paired_difference(a, "Pstar", "M1")))

    b = load_part_b("part_b_changed_field.csv")
    s = part_b_summary(b)
    print("\n## Part B changed field\n")
    print(f"labels correct: {s['labels correct']}/{s['N']}, lattice MAE {s['MAE']:.5f} angstrom, "
          f"mean score {s['score']:.2f}, same-label nominal lookup {s['lookup score']:.2f}")  # fmt: skip
    print(f"large errors (>= {LARGE_ERROR} angstrom): {s['large errors']}, unflagged: "
          f"{s['large and unflagged']}; warnings: {s['warned']} of {s['N']}\n")  # fmt: skip
    print(markdown(part_b_by_camera(b), {"MAE": 5}, "camera length (mm)"))

    print("\n## Axis uncertainty (P*, 256 cases), axis MAE in degrees\n")
    for name, value in uncertainty_summary(load_uncertainty()).items():
        print(f"{name}: {value:.3f}")

    print("\n## Part B thermal check (12 heated, 6 room controls)\n")
    print(markdown(thermal_summary(load_part_b("part_b_thermal.csv")), {"edge MAE": 5}, "material"))


if __name__ == "__main__":
    main()
