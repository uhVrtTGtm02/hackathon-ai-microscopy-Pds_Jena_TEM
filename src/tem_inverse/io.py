"""Reading the organizer cases and writing predictions.csv."""

import csv
import os
import uuid
from pathlib import Path

import numpy as np

COLUMNS = ("case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A")
PART_B_COLUMNS = ("case", "specimen", "a_A")  # the file written by part_b/run.py
ARRAYS = {"ctf": "image", "diffraction": "pattern"}


def read_cases(data_dir):
    """Rows of cases.csv in file order."""
    path = Path(data_dir) / "cases.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: --data must point to the folder that holds cases.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_array(data_dir, case):
    """The image or pattern of one row of cases.csv."""
    path = Path(data_dir) / case["file"]
    if not path.is_file():
        raise FileNotFoundError(f"missing input {path}")
    with np.load(path, allow_pickle=False) as archive:
        return archive[ARRAYS[case["part"]]]


def read_predictions(path, part_b=False):
    """Rows of a predictions file. With part_b the three columns of part_b/run.py are enough."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)  # strict: an unfinished quoted field is an error
        header = tuple(reader.fieldnames or ())
        if header != COLUMNS and not (part_b and header == PART_B_COLUMNS):
            raise ValueError(f"header must be {','.join(COLUMNS)}")
        return [{**dict.fromkeys(COLUMNS, ""), **row} for row in reader]


def check_outputs(*paths):
    """ValueError if two output paths are the same file or one lies in results/frozen. None is ignored."""
    resolved = [Path(path).resolve() for path in paths if path is not None]
    if len(set(resolved)) < len(resolved):
        raise ValueError("two outputs point to the same file")
    for path in resolved:
        if ("results", "frozen") in zip(path.parts, path.parts[1:-1], strict=False):
            raise ValueError(f"{path.name}: results/frozen holds the reference files, choose another folder")


def write_rows(path, rows, columns):
    """Write a CSV file in one step: an error leaves an existing file as it was."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        with partial.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
