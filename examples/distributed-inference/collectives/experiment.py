"""Local CPU/Gloo experiments. A parent deadline is independent of Gloo timeouts."""

from argparse import ArgumentParser
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def worker(rank, size, name, store, directory):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(store, size),
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=25),
    )
    log = Path(directory) / f"{name}-{rank}.jsonl"
    start = time.monotonic_ns()

    def emit(event, **fields):
        elapsed_us = (time.monotonic_ns() - start) // 1000
        with log.open("a") as f:
            print(json.dumps(dict(event=event, us=elapsed_us, **fields)), file=f)

    try:
        if name == "blocks":
            from exchange import run

            result = run(rank)
        else:
            from order import groups, rows

            result = rows(rank) if name == "rows" else groups(rank, name, emit)
        emit("result", data=result, torch=str(torch.__version__))
    finally:
        dist.destroy_process_group()


def launch(name, directory):
    size = 4 if name == "blocks" else 2
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        jobs = []
        try:
            limit = time.monotonic() + 90
            for rank in range(size):
                jobs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            __file__,
                            "_worker",
                            str(rank),
                            str(size),
                            name,
                            str(Path(tmp) / "store"),
                            directory,
                        ]
                    )
                )
            while True:
                codes = [j.poll() for j in jobs]
                if any(c for c in codes):
                    raise RuntimeError(f"{name}: worker exits {codes}")
                if None not in codes:
                    break
                if time.monotonic() >= limit:
                    raise TimeoutError(f"{name}: parent deadline exceeded")
                time.sleep(0.05)
        finally:
            for j in jobs:
                if j.poll() is None:
                    j.kill()
            for j in jobs:
                j.wait()
    logs = [
        [
            json.loads(line)
            for line in (directory / f"{name}-{r}.jsonl").read_text().splitlines()
        ]
        for r in range(size)
    ]
    assert all(log[-1]["event"] == "result" for log in logs)
    values = [log[-1]["data"] for log in logs]
    if name in ("blocks", "rows"):
        return values
    expected = dict(cycle=["error", "error"], leave=["error", "left"])
    assert values == expected.get(name, ["complete", "complete"]), values
    print(name, values, flush=True)
    # Keep the raw backend message in the local log. The portable copy gives
    # only the class of symptom, which may differ across machines.
    for log in logs:
        for item in log:
            if "detail" in item:
                text = item.pop("detail").lower()
                item["symptom"] = (
                    "timeout"
                    if "timeout" in text or "timed out" in text
                    else "connection" if "connection" in text else "other"
                )
    return logs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("blocks", "rows", "wait", "all"))
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for kind in ("blocks", "rows", "wait"):
        if a.suite in (kind, "all"):
            data = (
                {k: launch(k, root) for k in ("slow", "cycle", "leave", "restart")}
                if kind == "wait"
                else launch(kind, root)
            )
            path = root / f"{kind}.json"
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            print(path, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        _, _, r, p, *args = sys.argv
        worker(int(r), int(p), *args)
    else:
        main()
