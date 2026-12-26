"""Audit a planned paired comparison; descriptive differences, no significance test."""

import csv
from collections import defaultdict
from math import isfinite
from statistics import fmean
import sys


def read(path, header):
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != header.split(","):
            raise ValueError(f"{path}: expected {header}")
        for row in rows:
            if len(row) != len(header.split(",")) or any(
                not x.strip() or x != x.strip() for x in row
            ):
                raise ValueError(f"{path}:{rows.line_num}: blank or malformed field")
            yield row


def compare(plan, results):
    cases = set()
    units = {}
    groups = {}
    for group, split, unit, case in read(plan, "group,split,unit,case"):
        if split not in ("fit", "test") or groups.setdefault(group, split) != split:
            raise ValueError("unknown split or group reused across splits")
        if units.setdefault(unit, (group, split)) != (group, split) or (unit, case) in cases:
            raise ValueError("unit changed group or duplicate case")
        cases.add((unit, case))
    if "test" not in groups.values():
        raise ValueError("plan has no test units")
    missing = {(unit, case, arm) for unit, case in cases for arm in ("base", "new")}
    values = defaultdict(list)
    for unit, case, arm, value in read(results, "unit,case,arm,value"):
        k = unit, case, arm
        if k not in missing or not isfinite(float(value)):
            raise ValueError(f"{k}: unplanned, duplicate or nonfinite")
        missing.remove(k)
        values[unit, arm].append(float(value))
    if missing:
        raise ValueError(f"missing {len(missing)} rows, e.g. {min(missing)}")
    test = []
    for unit, (group, split) in sorted(units.items()):
        base, new = (fmean(values[unit, a]) for a in ("base", "new"))
        delta = new - base
        if not isfinite(delta):
            raise ValueError(f"{unit}: nonfinite difference, rescale values")
        print(split, group, unit, len(values[unit, "base"]), base, new, "difference", delta)
        if split == "test":
            test.append(delta)
    print("equal-weight test units", len(test), "mean difference", fmean(test))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 research/pairs.py PLAN.csv RESULTS.csv")
    compare(*sys.argv[1:])
