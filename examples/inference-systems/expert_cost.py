"""Expert row counts -> weight traffic hypothesis, useful and padded matrix work.

A row of routes is the set of experts applied to one input. No wall clock.
"""
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def hist(routes):
    return Counter(e for row in routes for e in row)


@dataclass(frozen=True)
class MatrixWork:
    groups: int
    rows: int
    padded: int

    def __sub__(self, old):
        return MatrixWork(self.groups - old.groups, self.rows - old.rows,
                          self.padded - old.padded)

    def weights(self, d, f, size):
        return self.groups * 3 * d * f * size

    def flops(self, d, f):
        return self.rows * 6 * d * f


def work(counts, tile=8):
    """Assume three dense matrices per expert and rounding up each expert's M."""
    if tile < 1 or any(m <= 0 for m in counts.values()):
        raise ValueError("positive group sizes and tile required")
    padded = sum((m + tile - 1) // tile * tile for m in counts.values())
    return MatrixWork(len(counts), sum(counts.values()), padded)


def extra(old, new, tile=8):
    """A single mixed grouped operation, relative to decode alone."""
    return work(old + new, tile) - work(old, tile)


def main():
    trace = json.loads((Path(__file__).parent / "results/online/routes.json").read_text())
    p = trace["requests"]["code"]["routes"]
    # Replay three consecutive rows as a decode scenario, NOT measured decoding.
    d = [hist([r]) for r in trace["requests"]["story"]["routes"][-3:]]
    chunks = [hist(p[i:i + 16]) for i in range(0, len(p), 16)]
    for name, parts in [("full", [hist(p)]), ("chunks", chunks)]:
        w = [work(c) for c in parts]
        print(name, "groups", sum(x.groups for x in w),
              "MiB", sum(x.weights(2048, 768, 2) for x in w) // 2**20,
              "FLOPs", sum(x.flops(2048, 768) for x in w),
              "padded rows", sum(x.padded for x in w))
    for i, (old, chunk) in enumerate(zip(d, chunks, strict=True), 1):
        print("round", i, "chunk increment", extra(old, chunk),
              "whole prompt increment", extra(old, hist(p)))
        assert extra(old, chunk).groups == len(set(chunk) - set(old))
    assert sum(extra(a, b).rows for a, b in zip(d, chunks)) == 48 * 8
    assert extra(Counter({1: 1}), Counter({1: 1})) == MatrixWork(0, 1, 0)
    assert extra(Counter({1: 8}), Counter({1: 1})) == MatrixWork(0, 1, 8)


if __name__ == "__main__":
    main()
