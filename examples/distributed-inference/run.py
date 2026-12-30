"""Run autonomous decoding, then (optionally) compare at fixed prefixes."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
TEXT = "A server has two workers. Each holds half of the key and value heads. Explain how to move the cache before the next token."
PROMPT = [
    32,
    3538,
    702,
    1378,
    7337,
    13,
    8886,
    9982,
    4279,
    315,
    279,
    1376,
    323,
    897,
    14629,
    13,
    81917,
    1246,
    311,
    3271,
    279,
    6500,
    1573,
    279,
    1790,
    3950,
    13,
]


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def pair(script, work, *args):
    jobs = []
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        store_path = str(Path(tmp).resolve() / "store")
        try:
            for r in [0, 1]:
                jobs.append(
                    subprocess.Popen(
                        [sys.executable, HERE / script, str(r), store_path, *args]
                    )
                )
            limit = time.monotonic() + 240
            while True:
                codes = [j.poll() for j in jobs]
                if any(c for c in codes):
                    raise RuntimeError(f"rank exit codes {codes}, see first traceback")
                if None not in codes:
                    break
                if time.monotonic() > limit:
                    raise TimeoutError("worker pair timeout")
                time.sleep(0.1)
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.terminate()
            for job in jobs:
                try:
                    job.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    job.kill()
                    job.wait()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--model", type=Path, help="local Qwen3-0.6B directory")
    p.add_argument("--ids", type=str, help="comma-separated token IDs")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--cut", type=int, help="split index for all MLPs")
    p.add_argument("--fault", choices=("heads", "residual", "skip"), default=None)
    p.add_argument(
        "--last-only",
        action="store_true",
        help="only the final query and output in the last layer, keep all KV",
    )
    p.add_argument("--reduction", choices=("gloo", "ring"), default="gloo")
    p.add_argument("--generate-only", action="store_true")
    a = p.parse_args()
    if a.model and not (a.model / "model.safetensors").is_file():
        p.error("model.safetensors missing")
    try:
        ids = (
            [int(i) for i in a.ids.split(",")]
            if a.ids is not None
            else (PROMPT if a.model else [8, 12, 5])
        )
    except ValueError:
        p.error("use --ids 8,12,5")
    f, v = (3072, 151936) if a.model else (12, 17)
    cut = f // 2 if a.cut is None else a.cut
    if not 0 < cut < f or not ids or min(ids) < 0 or max(ids) >= v:
        p.error(f"require 0 < cut < {f}, token IDs in [0,{v})")
    if not 1 <= a.steps <= 16 or len(ids) > 128:
        p.error("limit for this diagnostic: 1..128 prompt tokens and 1..16 selections")
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    model = str(a.model.resolve()) if a.model else ""
    cfg = dict(
        model="Qwen3-0.6B" if a.model else "fixture",
        prompt=ids,
        steps=a.steps,
        cut=cut,
        fault=a.fault,
    )
    if a.last_only:
        cfg["last_only"] = True
    if a.reduction == "ring":
        cfg["reduction"] = a.reduction
    save(root / "request.json", cfg)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    def execute(mode):
        pair("worker.py", root, root, model, mode)
        reports = [json.loads((root / f"{mode}{r}.json").read_text()) for r in [0, 1]]
        left, right = [h["steps"] for h in reports]
        for a0, a1 in zip(left, right, strict=True):
            if a0["candidates"] != a1["candidates"] or a0["token"] != a1["token"]:
                raise ValueError("rank disagreement")
        print(mode, [(s["length"], s["token"]) for s in left], flush=True)
        return reports

    result = dict(request=cfg, free=execute("free"))
    if not a.generate_only:
        subprocess.run([sys.executable, HERE / "reference.py", root, model], check=True)
        result["fixed"] = execute("fixed")
        subprocess.run([sys.executable, HERE / "compare.py", root], check=True)
        result["audit"] = json.loads((root / "audit.json").read_text())
    save(root / "result.json", result)


if __name__ == "__main__":
    main()
