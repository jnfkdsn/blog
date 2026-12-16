"""Count a single dense Transformer call. No device, no third-party packages."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

MIB = 1 << 20


@dataclass(frozen=True)
class Shape:
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    width: int
    intermediate: int
    vocab: int
    element: int

    @property
    def linear(self):
        """Matrix elements per layer, excluding the vocabulary head."""
        return self.hidden * (
            2 * (self.heads + self.kv_heads) * self.width + 3 * self.intermediate
        )

    @property
    def kv(self):
        return self.layers * 2 * self.kv_heads * self.width * self.element


MODELS = {
    "mini": Shape(2, 16, 4, 4, 4, 24, 32, 8),
    "q25": Shape(24, 896, 14, 2, 64, 4864, 151936, 2),
    "q3": Shape(28, 2048, 16, 8, 128, 6144, 151936, 2),
}


def from_record():
    events = json.loads((Path(__file__).parent / "results/vllm.json").read_text())
    row = next(r for r in events if r["event"] == "packed" and r["names"] == ["A", "B"])
    parts = [(row["pos"][a], b - a) for a, b in zip(row["starts"], row["starts"][1:])]
    return parts, len(row["take"])


def count(model, parts, projected, page=16):
    if not parts or page < 1 or any(h < 0 or q < 1 for h, q in parts):
        raise ValueError("expected nonnegative history, positive inputs and page size")
    rows = sum(q for h, q in parts)
    if not 0 <= projected <= rows:
        raise ValueError("count distinct projected rows from this call only")
    history = sum(h for h, q in parts)
    pairs = sum(q * h + q * (q + 1) // 2 for h, q in parts)
    lengths = [h + q for h, q in parts]
    layers = model.layers
    head = model.vocab * model.hidden
    linear = layers * model.linear
    return {
        "rows": rows,
        "projected": projected,
        "pairs": pairs,
        "flat_rectangle": rows * sum(lengths),
        "separate_rectangles": sum(q * (h + q) for h, q in parts),
        "padded_rectangle": len(parts) * max(q for _, q in parts) * max(lengths),
        "linear_flops": 2 * linear * rows,
        "attention_flops": 4 * layers * model.width * model.heads * pairs,
        "head_flops": 2 * head * projected,
        # A stated read-once model, not hardware counters.
        "weight_read": model.element * (linear + (head if projected else 0)),
        "history_read": history * model.kv,
        "kv_write": rows * model.kv,
        "live_kv": sum(lengths) * model.kv,
        "pages_before": sum((h + page - 1) // page for h, _ in parts),
        "pages_after": sum((x + page - 1) // page for x in lengths),
        "page_bytes": page * model.kv,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "segments",
        nargs="*",
        help="history:new for each request, or omit to read the vLLM A+B trace",
    )
    p.add_argument(
        "--model",
        choices=MODELS,
        help="default q25 for the trace, q3 for custom shapes",
    )
    p.add_argument(
        "--project",
        type=int,
        help="distinct rows, default one per request for custom shapes",
    )
    p.add_argument("--page", type=int, default=16)
    p.add_argument("--pool-mib", type=int, help="net KV budget in MiB")
    args = p.parse_args()
    if args.segments:
        parts = [tuple(map(int, x.split(":"))) for x in args.segments]
        n = len(parts)
    else:
        parts, n = from_record()
    name = args.model or ("q3" if args.segments else "q25")
    model = MODELS[name]
    r = count(model, parts, n if args.project is None else args.project, args.page)
    print(
        name, parts, "rows", r["rows"], "pairs", r["pairs"], "projected", r["projected"]
    )
    print(
        "per head per layer: flat, separate, padded",
        r["flat_rectangle"],
        r["separate_rectangles"],
        r["padded_rectangle"],
    )
    print(
        "matrix FLOPs: linear, attention, vocab",
        r["linear_flops"],
        r["attention_flops"],
        r["head_flops"],
        "total",
        sum(v for k, v in r.items() if k.endswith("_flops")),
    )
    print("read-once bytes: weights, old KV", r["weight_read"], r["history_read"])
    print("bytes: new KV, live KV", r["kv_write"], r["live_kv"])
    print(
        "pages before, after",
        r["pages_before"],
        r["pages_after"],
        "allocated MiB",
        r["pages_after"] * r["page_bytes"] / MIB,
    )
    if args.pool_mib is not None:
        if args.pool_mib < 0:
            p.error("negative pool")
        slots = args.pool_mib * MIB // r["page_bytes"]
        print("pool pages", slots, "remaining after call", slots - r["pages_after"])


if __name__ == "__main__":
    main()
