# %% Method comparison and plots.
from diffraction import read_pattern, center, discover, LAG, N, DG
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BLUE, ORANGE = "#26608d", "#c45416"


def compare(d, out):
    # Skip differences between different materials.
    methods = {
        "aligned": ("aligned_material", "rotated_a"),
        "graph": ("graph_material", "graph_a"),
        "spots": ("spot_material", "spot_a"),
        "median": ("aligned_material", "median_a"),
    }
    diff = d[
        ["case", "specimen", "camera_mm", "dose", "families", "possible_pairs", "graph_note"]
    ].copy()
    summary = []
    for method, (material, a) in methods.items():
        same = d[material].eq(d.specimen)
        signed = (d.a_A - d[a]).where(same)
        gap = signed.abs()
        diff[method + "_signed_A"] = signed
        diff[method + "_abs_A"] = gap
        summary.append(
            dict(
                method=method,
                matching_material=same.sum(),
                n=gap.count(),
                mean_signed_A=signed.mean(),
                mean_abs_A=gap.mean(),
                median_abs_A=gap.median(),
                max_abs_A=gap.max(),
            )
        )
    diff.to_csv(out / "differences.csv", index=False)
    stats = pd.DataFrame(summary)
    stats.to_csv(out / "statistics.csv", index=False)
    print(stats.to_string(index=False))
    for key in ["camera_mm", "specimen", "dose"]:
        grouped = d.groupby(key, dropna=False).agg(
            patterns=("case", "size"),
            min_rings=("families", "min"),
            max_rings=("families", "max"),
            flags=("review", "sum"),
            n_compared=("gap_A", "count"),
            median_gap_A=("gap_A", "median"),
        )
        if key == "specimen":
            grouped["median_a_A"] = d.groupby(key).a_A.median()
        grouped.to_csv(out / f"by_{key}.csv")
    return diff


def overview(d, out):
    fig, (counts, gaps, rings) = plt.subplots(1, 3, figsize=(15, 4.7), layout="constrained")
    colors = {"au": "#b7801b", "si": BLUE, "sto": "#397966"}
    for j, (m, part) in enumerate(d.groupby("specimen")):
        counts.barh(j, len(part), color=colors[m])
        counts.text(len(part), j, f"  {len(part)}   {part.a_A.median():.4f} Å", va="center")
    counts.set(
        yticks=range(d.specimen.nunique()),
        yticklabels=sorted(d.specimen.unique()),
        xlim=(0, d.specimen.value_counts().max() * 1.75),
        title="Predictions and median a",
        xlabel="Patterns",
    )
    cameras = sorted(d.camera_mm.unique())
    for i, (_, group) in enumerate(d.groupby("camera_mm")):
        x = i + np.linspace(-0.21, 0.21, len(group)) if len(group) > 1 else np.array([i])
        for ax, key in [(gaps, "gap_A"), (rings, "families")]:
            ax.scatter(x, group[key], color=BLUE)
            mask = group.review.to_numpy()
            ax.scatter(
                x[mask], group[key].to_numpy()[mask], s=100, facecolors="none", edgecolors=ORANGE
            )
            ax.set(xticks=range(len(cameras)), xticklabels=cameras, xlabel="Camera length (mm)")
        if group.gap_A.notna().any():
            gaps.hlines(group.gap_A.median(), i - 0.28, i + 0.28, color="black")
    gaps.set(title="Primary fit vs. comparison median", ylabel="Absolute difference (Å)")
    rings.set(title="Matched reflection families", ylabel="Number of rings")
    fig.suptitle("Orange outlines indicate limited or inconsistent evidence")
    fig.savefig(out / "summary.png", dpi=180)
    plt.close(fig)


def example(image, row, out):
    k = row.calibration
    c = center(image)
    g, nodes, corr, raw, signal, profiles, x = discover(image, k, c)
    ids = [int(p.split(":")[0]) for p in row.assignment.split()]
    labels = [p.split(":")[1] for p in row.assignment.split()]
    n = len(ids)
    colors = [BLUE, ORANGE] + ["#397966"] * n
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    beam, polar, peaks, shift, curve, graph = axes.flat
    fig.suptitle(f"{row.case}   |   {row.specimen}   |   a = {row.a_A:.4f} Å", fontsize=16)
    beam.imshow(np.log1p(image), cmap="gray")
    beam.plot(*c, "r+")
    beam.set(title="Matched rings")
    beam.set_axis_off()
    limits = (g[0] - DG / 2, g[-1] + DG / 2)
    polar.imshow(
        np.log1p(raw).T,
        extent=(*limits, -0.25, 359.75),
        origin="lower",
        aspect="auto",
        cmap="magma",
    )
    polar.set(title="Unwrapped pattern", xlabel="Spatial frequency (Å⁻¹)", ylabel="Angle (°)")
    peaks.plot(g, signal, color="black")
    peaks.set(
        title="Ring signal",
        xlabel="Spatial frequency (Å⁻¹)",
        ylim=(0, 1.35 * max(signal.max(), 1e-8)),
    )
    for j, i in enumerate(ids):
        r = nodes[i]["g"]
        beam.add_patch(
            plt.Circle(c, r / k, fill=False, color=colors[j] if j < 2 else "white", lw=1)
        )
        if j < 2:
            polar.axvline(r, color=colors[j], ls="--")
        peaks.axvline(r, color=colors[j], ls="--", lw=1)
        peaks.text(r, 1.05 * signal.max(), labels[j], rotation=90, ha="right", fontsize=9)
    if n:
        # One ring left? Compare it with itself.
        i, j = ids[0], ids[min(1, n - 1)]
        a, b = profiles[[i, j]]
        a = a / max(a.std(), 1e-12)
        b = b / max(b.std(), 1e-12)
        y = corr[i, j]
        lag = int(y[: N // 2].argmax()) if n > 1 else N // 2
        shift.plot(LAG, a, color=BLUE, label=labels[0])
        shift.plot(
            LAG, np.roll(b, -lag), color=ORANGE, label=f"{labels[min(1,n-1)]} shifted", alpha=0.85
        )
        shift.set(
            title=f"Left shift of {LAG[lag]:g}°",
            xlabel="Angle (°)",
            ylabel="Standardised intensity",
        )
        shift.legend()
        curve.plot(LAG[:361], y[:361], color="black")
        curve.plot(LAG[lag], y[lag], "o", color=ORANGE)
        curve.set(
            title="Cross-correlation" if n > 1 else "Self-correlation",
            xlabel="Angular shift (°)",
            ylabel="Correlation",
        )
        pd.DataFrame(dict(degrees=LAG, profile_a=a, profile_b=b, correlation=y)).to_csv(
            out / "profiles.csv", index=False
        )
        theta = np.arange(n) * 2 * np.pi / n
        pos = np.c_[np.cos(theta), np.sin(theta)] if n > 1 else np.zeros((1, 2))
        for u, (px, py) in enumerate(pos):
            for v in range(u):
                graph.plot(*pos[[u, v]].T, color="#303030" if u == 1 else "#cccccc", zorder=0)
            graph.scatter(px, py, s=1050, color=colors[u])
            graph.text(px, py, labels[u], color="white", ha="center", va="center")
        graph.set(
            xlim=(-1.24, 1.24),
            ylim=(-1.24, 1.24),
            aspect="equal",
            title=f"{n} rings, {n*(n-1)//2} possible pairs",
        )
        graph.set_axis_off()
    else:
        for ax in axes[1]:
            ax.set_axis_off()
        curve.set_title("No matched rings")
    fig.savefig(out / "rings.png", dpi=180)
    plt.close(fig)

    # Each row of x is one mean-centred angular profile.
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    limit = max(np.percentile(abs(x @ x.T / (N - 1)), 99.5), 1e-10)
    for ax, angle in zip(axes.flat, [0, 37, 45, 70.5, 90, 180]):
        cov = x @ np.roll(x, -round(2 * angle), axis=1).T / (N - 1)
        im = ax.imshow(
            cov, origin="lower", extent=(*limits, *limits), cmap="RdBu_r", vmin=-limit, vmax=limit
        )
        ax.set(title=f"{angle:g}°", xlabel="g₂ (Å⁻¹)", ylabel="g₁ (Å⁻¹)")
    fig.colorbar(im, ax=axes, label="Log-intensity covariance", shrink=0.75)
    fig.suptitle(f"{row.case}   |   Angular covariance")
    fig.savefig(out / "covariance.png", dpi=180)
    plt.close(fig)


# %% Use the CSV from run.py so we don't have to fit everything again
def plot_results(folder, results):
    d = pd.read_csv(
        results / "diagnostics.csv",
        dtype={"case": str},
        float_precision="round_trip",
        keep_default_na=False,
        na_values={k: [""] for k in ["a_A", "rotated_a", "graph_a", "spot_a", "gap_A", "median_a"]},
    )
    out = results / "analysis"
    out.mkdir(exist_ok=True)
    score_truth(folder, results, d)
    compare(d, out)
    overview(d, out)

    meta = pd.read_csv(folder / "cases.csv", dtype=str, keep_default_na=False).set_index("case")
    for row in d.itertuples(index=False):
        case = row.case
        dest = out / ("example_" + case.replace("/", "_").replace(chr(92), "_"))
        dest.mkdir(exist_ok=True)
        print("Plotting", case)
        example(read_pattern(folder, meta.loc[case]), row, dest)


# Only look at the answers once the predictions are on disk.
def score_truth(folder, results, d):
    path = folder / "TRUTH.csv"
    if not path.exists():
        print("No TRUTH.csv. Skipping scoring.")
        return

    truth = pd.read_csv(path, dtype={"case": str}, keep_default_na=False)
    truth = truth.loc[truth.specimen != "", ["case", "specimen", "a_A"]].copy()
    if truth.empty:
        print("No diffraction labels in TRUTH.csv")
        return
    truth.columns = ["case", "true_specimen", "true_a_A"]
    scores = truth.merge(d[["case", "specimen", "a_A", "dose"]], on="case",
                         how="left", validate="one_to_one")
    scores["correct"] = scores.specimen.str.strip().str.lower() == scores.true_specimen
    scores["error_A"] = scores.a_A - scores.true_a_A.astype(float)
    scores["abs_error_A"] = scores.error_A.abs()
    # Same two terms as the kit scorer. Missing predictions get zero.
    lattice = 50 * np.exp(-(scores.error_A / 0.02)**2)
    scores["points"] = 50 * scores.correct + lattice.fillna(0)
    scores.to_csv(results / "scores.csv", index=False)

    def summary(group):
        return dict(n=len(group), matched=group.specimen.count(),
                    accuracy=group.correct.mean(), mae_A=group.abs_error_A.mean(),
                    points=round(sum(group.points) / len(group), 1))

    total = summary(scores)
    rows = [dict(dose="all", **total)]
    for dose, group in scores.groupby("dose", dropna=False):
        rows.append(dict(dose=dose, **summary(group)))
    pd.DataFrame(rows).to_csv(results / "score_summary.csv", index=False)
    print(f"Part B score {total['points']}/100. Matched {total['matched']}/{len(scores)} truth IDs.")


