from pathlib import Path
from datetime import datetime

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"  # change this to the folder with cases.csv
OUTPUT_DIR = HERE / "results"

import sys
import os

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from diffraction import analyse, read_pattern


# %% Part B
def main():
    cases = pd.read_csv(DATA_DIR / "cases.csv", dtype=str, keep_default_na=False)
    if "part" in cases:
        cases = cases[cases.part == "diffraction"]
    rows = cases.to_dict("records")
    if not rows:
        raise ValueError("No diffraction cases in cases.csv")

    results = []
    for i, row in enumerate(rows, 1):
        image = read_pattern(DATA_DIR, row)
        fit = analyse(image, row)
        print(f"{i}/{len(rows)}  {row['case']}  {fit['specimen']}  {fit['a_A']:.6f} Å")
        results.append(dict(case=row["case"], dose=row.get("counts_per_px", ""), **fit))

    d = pd.DataFrame(results)
    # Compare a only when both fits picked the same material
    d["gap_A"] = (d.a_A - d.median_a).abs().where(d.specimen == d.aligned_material)
    out = OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    d.to_csv(out / "diagnostics.csv", index=False)

    if not np.isfinite(d.a_A).all() or (d.specimen == "").any() or not d.case.is_unique:
        raise ValueError("Check missing fits or duplicate cases in diagnostics.csv")

    predictions = d[["case", "specimen", "a_A"]]
    predictions.to_csv(out / "predictions.csv", index=False)
    print(d.groupby("specimen").a_A.agg(["size", "median"]))
    print("Median absolute difference (Å)", d.gap_A.median())
    print("Saved in", out)

    from analysis import plot_results
    plot_results(DATA_DIR, out)
    return d


if __name__ == "__main__":
    results = main()
