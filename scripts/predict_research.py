"""Predict the 60 CTF cases with a comparison method. None of these methods is the submission.

robust       the robust CTF fit (M1) that the submission starts from
residual-cnn the residual CNN (M6) on top of M1, needs PyTorch
direct-cnn   the direct CNN, from the image alone, needs PyTorch

The submission is made by part_a/run.py (P*).
"""

import argparse
import sys

from tem_inverse import part_a
from tem_inverse.io import COLUMNS, check_outputs, load_array, read_cases, write_rows
from tem_inverse.validation import problems


def _robust(images):
    return [part_a.estimate_robust(image) for image in images]


def _residual_cnn(images):
    from tem_inverse.ml import residual_cnn

    x, baseline = zip(*(part_a.features(image) for image in images), strict=True)
    return [p.lens for p in residual_cnn.predict_batch(x, baseline)]


def _direct_cnn(images):
    from tem_inverse.ml import direct_cnn

    return direct_cnn.predict(images)


METHODS = {"robust": _robust, "residual-cnn": _residual_cnn, "direct-cnn": _direct_cnn}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--data", required=True, help="folder that holds cases.csv, ctf/ and diffraction/")
    parser.add_argument("--output", required=True, help="CSV file to write")
    args = parser.parse_args(argv)

    check_outputs(args.output)
    cases = read_cases(args.data)
    ctf = [case for case in cases if case["part"] == "ctf"]
    for case in ctf:
        part_a.check_optics(case["kV"], case["Cs_mm"], case["pixel_A"])
    try:
        lens = METHODS[args.method]([load_array(args.data, case) for case in ctf])
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        print("this method needs PyTorch: install it with pip install .[ml]", file=sys.stderr)
        return 1
    rows = [
        {**dict.fromkeys(COLUMNS, ""), "case": case["case"], **est._asdict()}
        for case, est in zip(ctf, lens, strict=True)
    ]
    found = problems(rows, cases, ("ctf",))
    if found:
        print("\n".join(found), file=sys.stderr)
        return 1
    write_rows(args.output, rows, COLUMNS)
    print(f"wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
