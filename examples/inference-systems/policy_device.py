"""Measure the reader's paged engine. Run 'fit' before opening 'test'."""

import argparse
import json
from pathlib import Path
import flashinfer
import torch

from bench import inputs, specs
from engine.device_engine import Device
from engine.driver import drive
from measure import load
from policies import CHUNK, PAGES, ROWS, POLICIES, Planner, workloads
from serve import workspace


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("part", choices=["fit", "test"])
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    net, tokens, info = load(a.folder)
    device = Device(net, workspace(PAGES), PAGES)
    info.update(flashinfer=flashinfer.__version__, read="fa2", audit=False)
    drive(
        device,
        inputs(tokens, specs("warm", None, 2)),
        budget=ROWS,
        chunk=CHUNK,
        policy="evict",
    )
    with a.output.open("x") as f:

        def save(data):
            print(
                json.dumps(
                    data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                file=f,
                flush=True,
            )

        save(info)
        for name, jobs in workloads(a.part):
            if max(p + g - 1 for _, p, g in jobs) > PAGES * 16:
                raise ValueError("insufficient capacity for one request")
            orders = (
                (("fifo",),)
                if name not in ("code", "wave")
                else (POLICIES, POLICIES[::-1], ("decode", "four", "fifo"))
            )
            for order in orders:
                for key in order:
                    result = drive(
                        device,
                        inputs(tokens, jobs),
                        budget=ROWS,
                        chunk=CHUNK,
                        policy=key,
                        planner=Planner(),
                    )
                    save(dict(name=name, jobs=jobs, trace=result))
                    print(
                        name,
                        key,
                        len(result["turns"]),
                        round(result["turns"][-1]["end"], 1),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
