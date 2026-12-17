"""Frozen settings shipped with the package."""

import json
from importlib.resources import files


def _load(name):
    return json.loads((files("tem_inverse") / "configs" / name).read_text(encoding="utf-8"))


PART_A = _load("part_a.json")
PART_B = _load("part_b.json")
UPSTREAM = _load("upstream.json")
