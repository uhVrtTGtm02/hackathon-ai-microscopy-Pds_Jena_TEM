"""Get the organizer kit at the pinned commit and verify the 92 input arrays and cases.csv.

python scripts/prepare_data.py              downloads into external/kit
python scripts/prepare_data.py --kit PATH   uses an existing copy (the kit folder or its data folder)
"""

import argparse
import sys
from pathlib import Path

from tem_inverse.config import UPSTREAM
from tem_inverse.upstream import UpstreamError, checkout, verify

ROOT = Path(__file__).resolve().parents[1]


def data_folder(kit):
    kit = Path(kit)
    return kit if (kit / "cases.csv").is_file() else kit / UPSTREAM["kit"]["data"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kit", help="existing copy of the kit instead of a download")
    parser.add_argument(
        "--dest", default=ROOT / "external" / "kit", help="download folder (default external/kit)"
    )
    args = parser.parse_args(argv)
    try:
        if args.kit:
            data = data_folder(args.kit)
        else:
            data = data_folder(checkout(UPSTREAM["kit"]["url"], UPSTREAM["kit"]["commit"], args.dest))
        verify(data, UPSTREAM["data_sha256"], "organizer data")
    except UpstreamError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"verified {len(UPSTREAM['data_sha256'])} files")
    print(f"use: --data {data}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
