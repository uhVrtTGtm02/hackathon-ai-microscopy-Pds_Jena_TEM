"""Run the organizer reference CTF fitter (method M0) on the 60 public CTF cases.

The kit driver (kit/temview_kit/driver.mjs) is started with TEMVIEW_ROOT set to a TEM-view checkout and asked
for fit_ctf_image on each raw image, one JSON line per call. Pixel size 200/224 angstrom, 200 kV, Cs 1.2 mm.
Both folders come from scripts/prepare_data.py and scripts/prepare_assets.py.

python experiments/reference_ctf/run.py --data DATA [--kit KIT] [--temview TEMVIEW] [--reference]

--reference compares the result with results/frozen/part_a_M0.csv, which must agree exactly.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from tem_inverse.io import COLUMNS, check_outputs, load_array, read_cases, read_predictions, write_rows
from tem_inverse.part_a import check_image, check_optics

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "results" / "frozen" / "part_a_M0.csv"
FIT = ("defocus_nm", "astigmatism_nm", "astigmatism_deg")
ARGS = {"pixA": 200 / 224, "kV": 200, "Cs_mm": 1.2}


def request(call_id, image):
    """One JSON line asking the driver to fit one float32 image."""
    data = base64.b64encode(np.ascontiguousarray(image, dtype="<f4").tobytes()).decode()
    return json.dumps(
        {"id": call_id, "call": "fit_ctf_image", "args": {"b64img": data, "w": 224, "h": 224, **ARGS}}
    )


def fit_all(images, kit, temview):
    """Fit every image with one driver process; one result dict per image."""
    driver = Path(kit) / "kit" / "temview_kit" / "driver.mjs"
    for path in (driver, Path(temview) / "js" / "sim.js"):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found: run scripts/prepare_data.py and scripts/prepare_assets.py"
            )
    env = {**os.environ, "TEMVIEW_ROOT": str(temview)}
    command = ["node", str(driver)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
        if not json.loads(proc.stdout.readline())["result"]["ready"]:
            raise RuntimeError("driver did not report ready")
        results = []
        for i, image in enumerate(images, start=1):
            print(request(i, image), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            if reply.get("id") != i or "result" not in reply:
                raise RuntimeError(f"driver failed on image {i}: {reply}")
            results.append(reply["result"])
        proc.stdin.close()
    if proc.returncode != 0:
        raise RuntimeError(f"driver ended with exit code {proc.returncode}")
    return results


def compare(rows, reference):
    """Number of fitted values that differ from the reference file (0 means exact agreement)."""
    expected = read_predictions(reference)
    if [r["case"] for r in rows] != [r["case"] for r in expected]:
        raise ValueError("the cases differ from the reference file")
    return sum(float(a[key]) != float(b[key]) for a, b in zip(rows, expected, strict=True) for key in FIT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="folder that holds cases.csv and ctf/")
    parser.add_argument("--kit", default=ROOT / "external" / "kit")
    parser.add_argument("--temview", default=ROOT / "external" / "TEM-view")
    parser.add_argument("--out", default="runs/part_a_M0.csv")
    parser.add_argument("--reference", action="store_true", help="compare with results/frozen/part_a_M0.csv")
    args = parser.parse_args(argv)
    check_outputs(args.out)
    cases = [case for case in read_cases(args.data) if case["part"] == "ctf"]
    for case in cases:
        check_optics(case["kV"], case["Cs_mm"], case["pixel_A"])
    images = [check_image(load_array(args.data, case)) for case in cases]
    results = fit_all(images, args.kit, args.temview)
    rows = [
        {**dict.fromkeys(COLUMNS, ""), "case": case["case"], **{key: float(result[key]) for key in FIT}}
        for case, result in zip(cases, results, strict=True)
    ]
    write_rows(args.out, rows, COLUMNS)
    print(f"wrote {len(rows)} rows to {args.out}")
    if args.reference:
        differing = compare(rows, FROZEN)
        print(f"{differing} of {len(rows) * len(FIT)} fitted values differ from {FROZEN.name}")
        return int(differing > 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
