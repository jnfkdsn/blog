"""No MLIR, xDSL, PyTorch or GPU required. Recalculate the course tables."""
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
REF = HERE / "results"


def signed(bits):
    return bits if bits < 8 else bits - 16


def four_bits():
    # Decode all bit patterns. The executable reference is a case split.
    count = [0] * 5
    for args in product(range(16), repeat=4):
        x, lo, hi, t = map(signed, args)
        if lo > hi:
            continue
        y = lo if x < lo else hi if x > hi else x
        tests = [hi < t, hi <= t, hi <= t and not y < t,
                 hi < t and not y < t, y > hi]
        for i, test in enumerate(tests):
            count[i] += test
    assert count == [10880, 13056, 936, 0, 0]
    print("strict domain, relaxed domain, relaxed failures, strict failures, bound failures:", *count)

    for a, b in product(range(16), repeat=2):
        different = (a ^ b) & 8
        negative = ((a if different else (a - b) % 16) & 8) != 0
        assert negative == (signed(a) < signed(b))
    print("signed comparison: 256 pairs")


def decisions(table=REF / "decisions.txt"):
    lines = table.read_text().splitlines()
    header = ["high-ignore", "high-facts", "early-ignore", "early-facts", "canon", "stock"]
    if not lines or lines[0].split() != ["case", *header]:
        raise ValueError("unexpected decision columns")
    expected = {f"{p}_{u}_{t}" for p in ("direct", "before", "spare", "after")
                for u in range(97, 102) for t in (99, 100, 101)}
    counts = [0] * len(header)
    opportunities = 0
    for line in lines[1:]:
        key, *bits = line.split()
        if key not in expected:
            raise ValueError(f"unknown or repeated site: {key}")
        expected.remove(key)
        path, u, t = key.split("_")
        # All possible values at the clamp can be produced by signed i8 inputs.
        # An unconstrained call after it can also return the witness 127.
        possible = []
        for x in range(-128, 128):
            y = -4 if x < -4 else int(u) if x > int(u) else x
            possible.append(x if path == "after" else y)
        always = all(v < int(t) for v in possible)
        opportunities += always
        # Version-specific predictions, independent of the observed counts.
        # StaticBounds or minsi can establish below(100). The consumer in
        # Flow.cpp only uses that fact when comparing against exactly 100.
        fires = path != "after" and int(u) < 100 and int(t) == 100
        # On this grid alone the stock range pass sees the exact upper bound.
        plan = (fires, fires, False, fires, False, path != "after" and int(u) < int(t))
        if len(bits) != len(header) or not set(bits) <= {"0", "1"}:
            raise ValueError(f"malformed decisions: {key}")
        for i, bit in enumerate(bits):
            if int(bit) and not always:
                raise ValueError(f"unsound replacement: {key} {header[i]}")
            if int(bit) != plan[i]:
                raise ValueError(f"policy mismatch: {key} {header[i]} "
                                 f"expected {int(plan[i])}, got {bit}")
            counts[i] += int(bit)
    if expected:
        raise ValueError(f"missing sites: {sorted(expected)}")
    print("60 sites, guaranteed:", opportunities, dict(zip(header, counts)))
    assert counts == [9, 9, 0, 9, 0, 27] and opportunities == 27


def rows(path, header):
    text = path.read_text()
    assert text.endswith("\n")
    labels, *data = text.splitlines()
    assert labels == header
    return [line.split() for line in data]


def cpu(path):
    groups = defaultdict(list)
    todo = {(str(i), str(n), str(e), mode, policy)
            for n in (128, 2048) for e in (1, n // 4) for mode in ("high", "early", "stock")
            for policy in ("all", "slice") for i in range(12)}
    for i, n, e, m, p, k, ms, rss in rows(path, "round n changed mode policy reanalyzed wall_ms peak_KiB"):
        todo.remove((i, n, e, m, p))
        assert k == (n if p == "all" else e)
        assert 0 < float(ms) < math.inf and int(rss) > 0
        groups[int(n), int(e), m, p].append((float(ms), int(rss) / 1024))
    assert not todo
    print("n edited mode policy median_ms median_MiB")
    for key, values in sorted(groups.items()):
        print(*key, *(f"{median(v):.3f}" for v in zip(*values)))


def profile(path):
    todo = {(i, m) for i in range(12) for m in ("high", "early", "stock")}
    groups = defaultdict(list)
    for i, m, a, b, c, d, e in rows(path, "round mode parser_ms pass_ms output_ms rest_ms total_ms"):
        todo.remove((int(i), m))
        values = list(map(float, (a, b, c, d, e)))
        assert all(0 <= v < math.inf for v in values)
        groups[m].append(values)
    assert not todo
    print("mode median_ms: parser pass output rest total")
    for m, group in groups.items():
        print(m, *(f"{median(v):.2f}" for v in zip(*group)))


def gpu(path):
    times = []
    for i, first, normal, plain in rows(path, "round first normal_us plain_us"):
        assert int(i) == len(times) and first == ("plain" if len(times) % 2 else "normal")
        a, b = float(normal), float(plain)
        assert 0 < a < math.inf and 0 < b < math.inf
        times.append((a, b, b - a))
    assert len(times) == 40
    for order in (times, times[::2], times[1::2]):
        print("pairs, median normal, plain, paired plain-normal (us):", len(order),
              *(f"{median(v):.6f}" for v in zip(*order)))
    for case, n in (("normal", 1), ("plain", 0), ("row", 0)):
        assert (REF / (case + ".ttgir")).read_text().count("ttg.convert_layout") == n


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use python3 without -O")
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--decisions", type=Path, default=REF / "decisions.txt")
    p.add_argument("--cpu", type=Path, default=REF / "cpu.txt")
    p.add_argument("--gpu", type=Path, default=REF / "gpu.txt")
    p.add_argument("--profile", type=Path, default=REF / "timers.txt")
    args = p.parse_args()
    four_bits()
    decisions(args.decisions)
    cpu(args.cpu)
    profile(args.profile)
    gpu(args.gpu)
