"""Run local Qwen3 on arriving text requests. No server or remote model."""

import argparse
import json
import math
from pathlib import Path

import flashinfer
import torch
from transformers import AutoTokenizer
from engine.device_engine import Device
from engine.driver import drive
from measure import MIB, load

ROOT = Path(__file__).parent


def encode(tokenizer, raw):
    if not isinstance(raw, dict) or not raw:
        raise ValueError("expected a nonempty object keyed by request name")
    cases = {}
    for name, x in raw.items():
        at = x["at"]
        limit = x["limit"]
        if (
            not name
            or not math.isfinite(at)
            or at < 0
            or type(limit) is not int
            or limit < 1
        ):
            raise ValueError(name)
        ids = tokenizer.encode(x["text"], add_special_tokens=False)
        if not ids or len(ids) + limit - 1 > 32768:
            raise ValueError("check input length and generation cap")
        for t in x.get("score", []):
            if type(t) is not int or not 0 < t < len(ids):
                raise ValueError("invalid target position")
        if "cancel_after" in x and (
            type(x["cancel_after"]) is not int or x["cancel_after"] < 1
        ):
            raise ValueError("invalid cancellation boundary")
        cases[name] = dict(x, ids=ids)
    return cases


def workspace(pages):
    w = torch.empty(128 * MIB, device="cuda", dtype=torch.uint8)
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    if pages <= 0 or pages * 16 * 112 * 1024 + 512 * MIB > free:
        raise ValueError(
            f"adjust page budget, free after workspace {free / MIB:.1f} MiB"
        )
    return w


def show(name, index, token, piece):
    print(f"{name} {index} [{token}] {piece!r}", flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case", type=Path, default=ROOT / "cases/library.json")
    p.add_argument("--pages", type=int, default=2)
    p.add_argument("--rows", type=int, default=12)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--policy", choices=["reserve", "evict", "wait"], default="evict")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--gather", action="store_true")
    p.add_argument("--eos", action="store_true")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.folder, local_files_only=True)
    cases = encode(tok, json.loads(a.case.read_text(encoding="utf-8")))
    net, _, info = load(a.folder)
    info.update(
        flashinfer=flashinfer.__version__,
        read="gather" if a.gather else "fa2",
        audit=a.audit,
    )
    gpu = Device(net, workspace(a.pages), a.pages, audit=a.audit, direct=not a.gather)
    if a.audit and any(
        len(c["ids"]) + c["limit"] - 1 > 128
        for c in cases.values()
        if len(c["ids"]) + c["limit"] - 1 <= 16 * a.pages
    ):
        p.error("use small cases for the full-vocabulary reference (<=128 positions)")
    stop = net.generation_config.eos_token_id if a.eos else []
    if isinstance(stop, int):
        stop = [stop]
    if any(i >= net.config.vocab_size for c in cases.values() for i in c["ids"]):
        raise ValueError("bad token")
    with a.output.open("x", encoding="utf-8") as out:
        trace = drive(
            gpu,
            cases,
            budget=a.rows,
            chunk=a.chunk,
            policy=a.policy,
            tokenizer=tok,
            stream=show,
            stop_ids=stop,
        )
        json.dump(
            dict(model=info, requests=cases, trace=trace),
            out,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        out.write("\n")
        print(
            "turns",
            len(trace["turns"]),
            "rejected",
            trace["rejected"],
            "free",
            len(gpu.pool.free()),
        )


if __name__ == "__main__":
    main()
