"""Submission inference: P* for the images and the guarded estimator for the diffraction patterns."""

import argparse
import os
import sys
import time

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # the recorded results used one numerical thread

from . import part_a, part_b  # noqa: E402
from .io import COLUMNS, check_outputs, load_array, read_cases, write_rows  # noqa: E402
from .validation import PARTS, problems  # noqa: E402


def _blank(case):
    return {**dict.fromkeys(COLUMNS, ""), "case": case["case"]}


def predict_part_a(data_dir):
    """Rows for the CTF cases, in the order of cases.csv."""
    rows = []
    for case in read_cases(data_dir):
        if case["part"] == "ctf":
            part_a.check_optics(case["kV"], case["Cs_mm"], case["pixel_A"])
            rows.append({**_blank(case), **part_a.estimate(load_array(data_dir, case))._asdict()})
    return rows


def predict_part_b(data_dir, template_source):
    """(rows, diagnostics) for the diffraction cases, in the order of cases.csv."""
    part_b.templates.load(template_source)
    rows, diagnostics = [], []
    for case in read_cases(data_dir):
        if case["part"] == "diffraction":
            result = part_b.estimate(
                load_array(data_dir, case), case["camera_length_mm"], case["k_per_px_invA"], case["kV"]
            )
            rows.append({**_blank(case), "specimen": result["specimen"], "a_A": result["a_A"]})
            diagnostics.append({"case": case["case"], **result})
    return rows, diagnostics


def predict_all(data_dir, template_source):
    """All 92 rows in the order of cases.csv, and the Part B diagnostics."""
    rows_b, diagnostics = predict_part_b(data_dir, template_source)
    by_case = {row["case"]: row for row in predict_part_a(data_dir) + rows_b}
    return [by_case[case["case"]] for case in read_cases(data_dir)], diagnostics


def main(argv=None, part=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if part is None:
        parser.add_argument("--part", choices=sorted(PARTS), default="all")
    parser.add_argument("--data", required=True, help="folder that holds cases.csv, ctf/ and diffraction/")
    parser.add_argument("--output", required=True, help="CSV file to write")
    if part != "a":
        parser.add_argument(
            "--templates",
            default="part_b/templates.npz",
            help="reference patterns: this archive, or the folder written by scripts/prepare_assets.py",
        )
        parser.add_argument("--diagnostics", help="optional CSV with every Part B diagnostic field")
    args = parser.parse_args(argv)
    part = part or args.part
    try:
        check_outputs(args.output, getattr(args, "diagnostics", None))
    except ValueError as error:
        parser.error(str(error))

    start = time.perf_counter()
    diagnostics = []
    if part == "a":
        rows = predict_part_a(args.data)
    elif part == "b":
        rows, diagnostics = predict_part_b(args.data, args.templates)
    else:
        rows, diagnostics = predict_all(args.data, args.templates)
    seconds = time.perf_counter() - start

    found = problems(rows, read_cases(args.data), PARTS[part])
    if found:
        print("\n".join(found), file=sys.stderr)
        return 1
    write_rows(args.output, rows, COLUMNS)
    if diagnostics and args.diagnostics:
        write_rows(args.diagnostics, diagnostics, list(diagnostics[0]))
    print(f"wrote {len(rows)} rows to {args.output} in {seconds:.1f} s")
    flagged = [d["case"] for d in diagnostics if d["review"]]
    if flagged:
        print(f"weak geometric support, review advised: {', '.join(flagged)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
