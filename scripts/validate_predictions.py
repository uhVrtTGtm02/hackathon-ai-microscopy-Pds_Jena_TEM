"""Check the format of predictions.csv and, optionally, compare it with a reference file.

The default expects all 92 rows. --part a or --part b checks the output of part_a/run.py or part_b/run.py.
"""

import argparse
import sys

from tem_inverse.io import read_cases, read_predictions
from tem_inverse.validation import PARTS, largest_differences, problems

TOLERANCE = {"defocus_nm": 1e-6, "astigmatism_nm": 1e-6, "astigmatism_deg": 1e-6, "a_A": 1e-9}
KEYS = {"a": ("defocus_nm", "astigmatism_nm", "astigmatism_deg"), "b": ("a_A",), "all": tuple(TOLERANCE)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("predictions")
    parser.add_argument("--data", required=True, help="folder that holds cases.csv")
    parser.add_argument("--reference", help="for example results/frozen/predictions.csv")
    parser.add_argument("--part", choices=sorted(PARTS), default="all", help="which rows the file holds")
    args = parser.parse_args(argv)
    rows = read_predictions(args.predictions, part_b=args.part == "b")
    cases = read_cases(args.data)
    found = problems(rows, cases, PARTS[args.part])
    if found:
        print("\n".join(found), file=sys.stderr)
        return 1
    print(f"format valid: {len(rows)} rows")
    if args.reference:
        other_part = {case["case"] for case in cases if case["part"] not in PARTS[args.part]}
        reference = read_predictions(args.reference, part_b=args.part == "b")
        worst = largest_differences(rows, [row for row in reference if row["case"] not in other_part])
        for key in KEYS[args.part]:
            print(f"largest difference in {key}: {worst[key]:.3g} (tolerance {TOLERANCE[key]:g})")
        if any(worst[key] > TOLERANCE[key] for key in KEYS[args.part]):
            print("the predictions differ from the reference", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
