"""Relate a host-side clone to its kernel without relying on the kernel name."""

import json
import sys
from pathlib import Path


def chain(path):
    events = json.loads(path.read_text())["traceEvents"]
    cpu = [e for e in events if e.get("cat") == "cpu_op"]
    calls = [
        e
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and "LaunchKernel" in e["name"]
    ]
    trace = []
    for dev in sorted((e for e in events if e.get("cat") == "kernel"), key=lambda t: t["ts"]):
        corr = dev["args"]["correlation"]
        (launch,) = [e for e in calls if e["args"].get("correlation") == corr]
        operations = [
            e
            for e in cpu
            if e["tid"] == launch["tid"] and e["ts"] <= launch["ts"] < e["ts"] + e["dur"]
        ]
        stack = sorted(operations, key=lambda e: -e["dur"])
        external = launch["args"].get("External id")
        trace.append(
            dict(
                stack=[e["name"] for e in stack],
                cpu_ids=[e["args"].get("External id") for e in stack],
                external=external,
                correlation=corr,
                api=launch["name"],
                device=dev["name"][:95],
            )
        )
    return trace


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(json.dumps({k: chain(folder / (k + ".trace")) for k in ("view", "packed")}, indent=1))
