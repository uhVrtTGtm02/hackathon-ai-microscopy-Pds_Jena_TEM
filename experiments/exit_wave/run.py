"""Run the exit-wave comparison method on the 60 public CTF cases.

This is a research comparison. It is not used for the submission. The method assumes the exact simulated
specimen (the default gold specimen of TEM-view) and fits its known exit wave. That is why it passes its
own acceptance gate on all 60 public cases and on none of 256 local images that use other specimens.

python experiments/exit_wave/run.py --data DATA --out runs/part_a_exit_wave.csv [--reference]

--reference compares the result with results/frozen/part_a_exit_wave.csv. The inputs come from
scripts/prepare_assets.py (assets/exit_wave, or the folder in TEM_INVERSE_EXIT_WAVE).
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

from tem_inverse.config import UPSTREAM
from tem_inverse.io import check_outputs, load_array, read_cases, write_rows
from tem_inverse.part_a import check_image, check_optics
from tem_inverse.upstream import verify

ROOT = Path(__file__).resolve().parents[2]

FROZEN = ROOT / "results" / "frozen" / "part_a_exit_wave.csv"
COLUMNS = (
    "case",
    "defocus_nm",
    "astigmatism_nm",
    "astigmatism_deg",
    "method",
    "hidden_corr",
    "full_corr",
    "review",
)
TEXT = ("case", "method", "review")
TOLERANCE = 1e-6  # numerical noise between platforms; the recorded run differs by less


def run(data_dir):
    assets = os.environ.get("TEM_INVERSE_EXIT_WAVE", ROOT / "assets" / "exit_wave")
    verify(assets, UPSTREAM["exit_wave_sha256"], "exit-wave inputs")
    import exit_wave  # reads its input files on import

    rows = []
    for case in read_cases(data_dir):
        if case["part"] == "ctf":
            check_optics(case["kV"], case["Cs_mm"], case["pixel_A"])
            result = exit_wave.analyse(check_image(load_array(data_dir, case)).astype(float), case)
            rows.append({"case": case["case"], **{key: str(result[key]) for key in COLUMNS[1:]}})
    return rows


def compare(rows, reference):
    """Largest absolute difference in the numeric columns, or None if the text columns or cases differ."""
    with Path(reference).open(newline="", encoding="utf-8") as stream:
        expected = list(csv.DictReader(stream))
    if [r["case"] for r in rows] != [r["case"] for r in expected]:
        return None
    if any(a[key] != b[key] for a, b in zip(rows, expected, strict=True) for key in TEXT):
        return None
    numbers = [key for key in COLUMNS if key not in TEXT]
    gaps = [
        abs(float(a[key]) - float(b[key])) for a, b in zip(rows, expected, strict=True) for key in numbers
    ]
    return float(np.max(gaps))  # np.max keeps a NaN


def agrees(gap):
    return gap is not None and gap <= TOLERANCE  # false for NaN


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="folder that holds cases.csv and ctf/")
    parser.add_argument("--out", default="runs/part_a_exit_wave.csv")
    parser.add_argument(
        "--reference", action="store_true", help="compare with results/frozen/part_a_exit_wave.csv"
    )
    args = parser.parse_args(argv)
    check_outputs(args.out)
    rows = run(args.data)
    write_rows(args.out, rows, COLUMNS)
    print(f"wrote {len(rows)} rows to {args.out}")
    if args.reference:
        gap = compare(rows, FROZEN)
        if not agrees(gap):
            print(f"differs from {FROZEN.name}: largest numeric difference {gap}", file=sys.stderr)
            return 1
        print(f"agrees with {FROZEN.name}: largest numeric difference {gap:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
