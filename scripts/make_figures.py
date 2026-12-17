"""Draw the repository figures from the saved metrics and the official input arrays.

    python scripts/make_figures.py --data PATH_TO_DATA [--output results/figures]

Each figure is written as PNG (300 dpi) and PDF (embedded TrueType fonts) with the same name.
"""

import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from summarize_results import (  # noqa: E402
    DOSES,
    LARGE_ERROR,
    load_part_a,
    load_part_b,
    load_uncertainty,
    part_a_scores,
    retention_curve,
)

from tem_inverse.config import PART_A  # noqa: E402
from tem_inverse.io import load_array, read_cases  # noqa: E402
from tem_inverse.part_a import ctf_physics as cp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREEN, ORANGE, RED, GRAY, CYAN = "#0057e7", "#00a86b", "#ff8c00", "#e8000b", "#6b6b6b", "#00d4ff"
PANEL_IN = 3.54  # 9 cm per panel, 16 pt text
Q_MAX = cp.Q_STEP * 104  # highest spatial frequency of the fitted band, 1/angstrom
MATERIALS = {"au": "Au", "si": "Si", "sto": "SrTiO$_3$"}

plt.rcParams.update({
    "pdf.fonttype": 42, "font.size": 16, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14, "axes.linewidth": 1.4, "lines.linewidth": 2.5, "lines.markersize": 9,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
    "axes.prop_cycle": plt.cycler(color=[BLUE, GREEN, ORANGE, RED]),
})  # fmt: skip


def save(fig, output, name):
    for suffix, options in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(Path(output) / f"{name}.{suffix}", bbox_inches="tight", pad_inches=0.05, **options)
    plt.close(fig)


def _ticks(ax, count=4):
    ax.xaxis.set_major_locator(plt.MaxNLocator(count))
    ax.yaxis.set_major_locator(plt.MaxNLocator(count))


def _dose(case):
    """Counts per pixel of a case, infinite for the noise-free ones."""
    try:
        return float(case["counts_per_px"])
    except ValueError:
        return float("inf")


def _predictions():
    with (ROOT / "results" / "frozen" / "predictions.csv").open(newline="") as stream:
        return {row["case"]: row for row in csv.DictReader(stream)}


def _log_spectrum(image):
    """Log power spectrum of the mean-normalised, windowed image, zero frequency at the centre."""
    window = cp.tukey_window()
    spectrum = np.fft.fftshift(np.fft.fft2((image / image.mean() - 1) * np.outer(window, window)))
    return np.log(np.abs(spectrum) ** 2 + 1e-12)


def _ring_phase(row):
    """2*chi on a q grid for the frozen P* prediction, with the focus offset removed again."""
    f = float(row["defocus_nm"]) - PART_A["focus_offset_nm"]
    a, axis = float(row["astigmatism_nm"]), np.deg2rad(float(row["astigmatism_deg"]))
    q = np.linspace(-Q_MAX, Q_MAX, 500)
    qx, qy = np.meshgrid(q, q)  # qy runs along image rows
    psi = cp.psi((f, a * np.cos(2 * axis), a * np.sin(2 * axis)), np.hypot(qx, qy), np.arctan2(qy, qx))
    return qx, qy, psi


def task_part_a(data, output):
    cases = [c for c in read_cases(data) if c["part"] == "ctf"]
    predictions = _predictions()
    case = max(cases, key=lambda c: (_dose(c), float(predictions[c["case"]]["astigmatism_nm"])))
    image, row = load_array(data, case), predictions[case["case"]]
    spectrum = _log_spectrum(image)
    centre, half = image.shape[0] // 2, round(Q_MAX / cp.Q_STEP)
    crop = spectrum[centre - half : centre + half + 1, centre - half : centre + half + 1]
    extent = (-Q_MAX, Q_MAX, Q_MAX, -Q_MAX)
    low, high = np.percentile(crop, [5, 99.5])
    fig, axes = plt.subplots(1, 3, figsize=(3 * PANEL_IN + 0.9, PANEL_IN + 0.3))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_xlabel("x (pixel)")
    axes[0].set_ylabel("y (pixel)")
    for ax in axes[1:]:
        ax.imshow(crop, cmap="gray", vmin=low, vmax=high, extent=extent)
        ax.set_xlabel("$q_x$ (1/Å)")
    axes[1].set_ylabel("$q_y$ (1/Å)")
    qx, qy, psi = _ring_phase(row)
    low_k, high_k = np.floor(psi.min() / (2 * np.pi)) + 1, np.ceil(psi.max() / (2 * np.pi))
    rings = axes[2].contour(qx, qy, psi, levels=2 * np.pi * np.arange(low_k, high_k), colors=CYAN,
                            linewidths=2.0, negative_linestyles="solid")  # fmt: skip
    rings.set_clip_path(plt.Circle((0, 0), Q_MAX, transform=axes[2].transData))  # only the fitted band
    axes[2].set_ylim(Q_MAX, -Q_MAX)
    for ax in axes:
        _ticks(ax, 3)
    fig.tight_layout()
    save(fig, output, "task_part_a")
    return case["case"]


def task_part_b(data, output):
    cases = [c for c in read_cases(data) if c["part"] == "diffraction"]
    predictions = _predictions()
    fig, axes = plt.subplots(1, 3, figsize=(3 * PANEL_IN + 0.9, PANEL_IN + 0.5))
    chosen = []
    for ax, (key, name) in zip(axes, MATERIALS.items(), strict=True):
        pool = [c for c in cases if predictions[c["case"]]["specimen"] == key]
        case = max(pool, key=lambda c: (_dose(c), -float(c["camera_length_mm"])))
        pattern = load_array(data, case)
        k = float(case["k_per_px_invA"])
        half = pattern.shape[0] / 2 * k
        ax.imshow(np.log1p(pattern), cmap="gray", extent=(-half, half, half, -half))
        ax.set_xlabel(f"$g_x$ (1/Å), {name}\nL = {case['camera_length_mm']} mm")
        _ticks(ax, 3)
        chosen.append(case["case"])
    axes[0].set_ylabel("$g_y$ (1/Å)")
    fig.tight_layout()
    save(fig, output, "task_part_b")
    return chosen


def part_a_scores_figure(output):
    table = part_a_scores(load_part_a()).drop(columns="All")
    colors = {"M0": GRAY, "direct CNN": ORANGE, "M1": BLUE, "M6": GREEN, "P*": RED}
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL_IN + 0.9, PANEL_IN + 0.8))
    for ax, methods in zip(axes, (list(colors), ["M1", "M6", "P*"]), strict=True):
        for method in methods:
            ax.plot(range(len(DOSES)), table.loc[method], marker="o", color=colors[method], label=method)
        ax.set_xticks(range(len(DOSES)), list(table.columns), rotation=30)
        ax.set_xlabel("counts per pixel")
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    for ax in axes:
        ax.set_ylabel("mean score")
    axes[0].set_ylim(77, 101)
    axes[0].set_yticks([80, 90, 100])
    axes[0].legend(frameon=False, loc="center right")
    fig.tight_layout()
    save(fig, output, "part_a_scores")


def part_b_camera_length(output):
    b = load_part_b("part_b_changed_field.csv")
    lengths = sorted(b.L.unique())
    rng = np.random.default_rng(1)
    x = b.L.map(lengths.index) + rng.uniform(-0.3, 0.3, len(b))
    fig, ax = plt.subplots(figsize=(PANEL_IN + 1.2, PANEL_IN + 0.5))
    for flagged, color, marker, label in ((False, BLUE, "o", "not flagged"), (True, ORANGE, "^", "flagged")):
        rows = b.review == flagged
        ax.scatter(x[rows], b.absolute[rows].clip(lower=1e-5), s=45, color=color, marker=marker, label=label,
                   edgecolor="black", linewidth=0.6)  # fmt: skip
    ax.axhline(LARGE_ERROR, color=RED, linewidth=2.0)
    ax.set_yscale("log")
    ax.set_xticks(range(len(lengths)), lengths)
    ax.set_xlabel("camera length (mm)")
    ax.set_ylabel("absolute error (Å)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=13)
    fig.tight_layout()
    save(fig, output, "part_b_camera_length")


def uncertainty_retention(output):
    u = load_uncertainty()
    error = u.axis_error
    fractions = np.arange(0.1, 1.0001, 0.05)
    fig, ax = plt.subplots(figsize=(PANEL_IN + 1.2, PANEL_IN + 0.5))
    ax.plot(fractions, retention_curve(error, u.axis_scale, fractions), color=BLUE, label="information scale")
    ax.plot(fractions, retention_curve(error, -u.A, fractions), color=GREEN, linestyle="--",
            label="inverse amplitude")  # fmt: skip
    ax.plot(fractions, np.full(len(fractions), error.mean()), color=GRAY, label="no ranking")
    ax.set_xlabel("fraction retained")
    ax.set_ylabel("axis MAE (°)")
    ax.set_ylim(bottom=0)
    _ticks(ax, 4)
    ax.legend(frameon=False, loc="lower right", fontsize=13)
    fig.tight_layout()
    save(fig, output, "uncertainty_retention")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.environ.get("TEM_INVERSE_DATA"), help="folder with cases.csv")
    parser.add_argument("--output", default=ROOT / "results" / "figures")
    args = parser.parse_args()
    if not args.data:
        parser.error("--data or TEM_INVERSE_DATA is required")
    Path(args.output).mkdir(parents=True, exist_ok=True)
    print("CTF case", task_part_a(args.data, args.output))
    print("diffraction cases", ", ".join(task_part_b(args.data, args.output)))
    part_a_scores_figure(args.output)
    part_b_camera_length(args.output)
    uncertainty_retention(args.output)


if __name__ == "__main__":
    main()
