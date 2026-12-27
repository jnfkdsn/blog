"""Small utilities for the optional CUDA experiments. Use the same timing protocol as MLA."""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "history"))
from timing import device as device, measure as measure


def relative(y, ref):
    error = (y.double() - ref.double()).norm()
    value = float(error / ref.double().norm().clamp_min(1e-20))
    assert 0 <= value < 0.04, value
    return value


def pair(y, ref):
    return [relative(a, b) for a, b in zip(y, ref, strict=True)]
