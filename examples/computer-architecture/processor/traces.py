"""Rows used in the figures. Only write a new path specified by the caller."""

from dataclasses import asdict
import json
import argparse
from pathlib import Path

from cores.pipe_check import check
from platform32 import load

SCENES = {
    "sum": ("sum", {}),
    "shared": ("sum", {"one_port": True}),
    "slow": ("sum", {"waits": [(2, 1)]}),
    "writers": ("writers", {}),
    "clash": ("clash", {"waits": [(1, 2)]}),
    "fault": ("clash", {"waits": [(1, 2)], "fail": (0, 0x2000)}),
    "reload": ("reload", {}),
    "pair": ("pair", {}),
    "early": ("early", {}),
    "pairFail": ("pair", {"fail": (1, 0x2004)}),
    "earlyFail": ("early", {"fail": (1, 0x2004)}),
}


def capture():
    result = {}
    for name, (image, opts) in SCENES.items():
        run = check(load(image), **opts)
        if run.status != ("response" if "fail" in opts else "end"):
            raise AssertionError((name, run.status))
        result[name] = [asdict(row) for row in run.trace]
    return result


def render():
    groups = []
    for name, rows in capture().items():
        lines = ",\n".join(json.dumps(r) for r in rows)
        groups.append(json.dumps(name) + ": [\n" + lines + "\n]")
    return "{\n" + ",\n".join(groups) + "\n}\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = render()
    with args.output.open("x") as f:
        f.write(data)
