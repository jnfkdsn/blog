"""Illustrative routing only. All sizes count one outgoing copy per message."""

from collections import Counter
import json
from pathlib import Path

# Two hosts (0/1) with two GPUs each. Each pair shares one network port.
HOSTS = {"stage": [0, 0, 1, 1], "split": [0, 1, 0, 1]}


def traffic(layout, size, feedback=False):
    host = HOSTS[layout]
    out, cut, hops = Counter(), Counter(), 0
    edges = []
    # TP2: collapse the same direction in two ring phases into one edge.
    for base in (0, 2):
        for _ in range(14 * 2):
            edges.extend([(base, base + 1, size), (base + 1, base, size)])
    edges.extend([(0, 2, size), (1, 3, size)])
    if feedback:  # 2 and 3 both computed the ID, only 2 sends it to stage 0.
        edges.extend([(2, 0, 4), (0, 1, 4)])
    for a, b, n in edges:
        out[a] += n
        remote = host[a] != host[b]
        if remote:
            cut[host[a], host[b]] += n
        # Logical links: GPU-switch-GPU, or GPU-NIC-switch-NIC-GPU.
        hops += n * (4 if remote else 2)
    return dict(
        out=list(map(out.get, range(4))),
        total=sum(out.values()),
        left_to_right=cut[0, 1],
        right_to_left=cut[1, 0],
        byte_hops=hops,
    )


def estimate(p, size, alpha_us=2, gb_s=20):
    # One full-duplex link per round, instantaneous arithmetic, no tail.
    depth = (p - 1).bit_length()
    transfer = size / (1000 * gb_s)
    return dict(
        ring_us=2 * (p - 1) * (alpha_us + transfer / p),
        tree_us=2 * depth * (alpha_us + transfer),
    )


def prediction(step, alpha_us=2, gb_s=20):
    """Two ranks on one full-duplex link. Sums only, no overlap or skew."""
    calls = step["sum_calls"]
    assert step["ring_messages"] == 2 * calls
    assert step["ring_bytes"] == step["sum_input_bytes"]
    startup = 2 * calls * alpha_us
    transfer = step["ring_bytes"] / (1000 * gb_s)
    return startup, transfer, startup + transfer


def examples():
    root = Path(__file__).resolve().parent / "results"
    for name, index in (("ring", 0), ("tail", 0), ("ring", 1)):
        record = json.loads((root / f"{name}-qwen.json").read_text())
        left, right = [rank["steps"][index] for rank in record["free"]]
        assert prediction(left) == prediction(right)
        for speed in (20, 10):
            print(
                name,
                left["rows"],
                "rows",
                left["ring_bytes"],
                "B per rank",
                speed,
                "GB/s (startup, transfer, total) us",
                tuple(round(t, 4) for t in prediction(left, gb_s=speed)),
            )


if __name__ == "__main__":
    examples()
    for n in (4096, 32000, 110592):
        # Four ranks only, same uniform links as estimate(), not a device model.
        print(
            n,
            "bytes",
            estimate(4, n),
            "three rounds (us)",
            3 * (2 + n / 40000),
            "two rounds (us)",
            2 * (2 + n / 20000),
        )
        for name in HOSTS:
            for bit in (False, True):
                print(name, "feedback", bit, traffic(name, n, bit))
