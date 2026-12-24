"""Recompute the chapter's comparisons from a measured run with no timing threshold."""

from fractions import Fraction
from pathlib import Path
from statistics import median
import sys

from cases import CAL, HELD, SAMPLES, WINDOWS
from plans import Plan

CANDIDATES = {"rows": {"save", "redo", "generic"}, "windows": {"direct", "packed"}}


def check_group(key, samples):
    expected = CANDIDATES[key[0]]
    if samples.keys() != expected:
        raise ValueError(f"{key}: expected {sorted(expected)}, got {sorted(samples)}")
    for name, times in samples.items():
        if len(times) != SAMPLES:
            raise ValueError(f"{key} {name}: expected {SAMPLES} rounds, got {len(times)}")


def load(path):
    """Parse one run of measure.py. No recommendations from a partial run."""
    builds, trials = {}, {}
    key = None
    raw = path.read_text()
    # measure.py terminates each record. A truncated last duration can still look numeric.
    if not raw.endswith("\n"):
        raise ValueError("incomplete measurement log: missing final newline")
    for line in raw.splitlines():
        tag, *values = line.split()
        if tag == "build":
            name, ns = values
            if name in builds or int(ns) < 0:
                raise ValueError(f"invalid build: {line}")
            builds[name] = int(ns)
        elif tag in CANDIDATES:
            if key is not None:
                check_group(key, trials[key])
            key = (tag, *map(int, values))
            if key in trials:
                raise ValueError(f"duplicate group: {key}")
            trials[key] = {}
            repetitions = None
        else:
            name, loops, ns = values
            if key is None or name not in CANDIDATES[key[0]]:
                raise ValueError(f"unexpected sample: {line}")
            if repetitions is None:
                repetitions = int(loops)
            if repetitions <= 0 or int(loops) != repetitions or int(ns) <= 0:
                raise ValueError(f"invalid measurement: {line}")
            samples = trials[key].setdefault(name, [])
            if len(samples) != int(tag):
                raise ValueError(f"missing or repeated trial before {line}")
            samples.append(Fraction(int(ns), repetitions))
    if key is not None:
        check_group(key, trials[key])

    expected = {("rows", m, n) for m, n in CAL + HELD}
    expected.update(("windows", q, percent) for q, percent in WINDOWS)
    if trials.keys() != expected:
        raise ValueError(f"missing or unexpected groups: {trials.keys() ^ expected}")
    required = {Plan(False, True).name}
    for _, n in CAL + HELD:
        required.update(Plan(False, save, n).name for save in (True, False))
    if builds.keys() != required:
        raise ValueError(f"missing or unexpected builds: {builds.keys() ^ required}")
    return builds, trials


def recommend(builds, trials, m, n, calls, guard_ns=0):
    """Offline estimate. Packed single-output, readable y, generic function already built."""
    if type(calls) is not int or calls < 0 or type(guard_ns) is not int or guard_ns < 0:
        raise ValueError("use nonnegative integers")
    fallback = Plan(False, True)
    samples = trials.get(("rows", m, n))
    if samples is None:
        return fallback
    check_group(("rows", m, n), samples)
    base = median(samples["generic"])
    best, gain = fallback, 0
    for method in ("save", "redo"):
        plan = Plan(False, method == "save", n)
        delta = base - median(samples[method]) - guard_ns
        saving = calls * delta - builds[plan.name]
        if saving > gain:
            best, gain = plan, saving
    return best


def compare(builds, trials):
    print("All times in ns/call. Pair within a round before taking the median difference.")
    for (kind, m, n), methods in trials.items():
        check_group((kind, m, n), methods)
        x, y = ("save", "redo") if kind == "rows" else ("direct", "packed")
        a, b = methods[x], methods[y]
        paired = [i - j for i, j in zip(a, b, strict=True)]
        print(kind, m, n, x, f"{float(median(a)):.3f}", y, f"{float(median(b)):.3f}")
        print(
            "  median(x-y)",
            f"{float(median(paired)):.3f}",
            "y faster",
            sum(v > 0 for v in paired),
        )
        if kind == "rows" and n == 17:
            # Existing generic library. Extra dispatch cost assumed zero.
            saving = median(methods["generic"]) - median(b)
            prep = builds["row_p17_redo_y"]
            q = prep // saving + 1 if saving > 0 else None
            print("  generic minus redo", float(saving), "first strict gain", q)
            paired_gain = median(g - r for g, r in zip(methods["generic"], b, strict=True))
            threshold = prep // paired_gain + 1 if paired_gain > 0 else None
            print("  median(generic-redo)", float(paired_gain), "first strict gain", threshold)
            for label, delta in (("separate", saving), ("paired", paired_gain)):
                print(
                    "  at 4200:",
                    label,
                    "estimated savings (ms)",
                    f"{float(4200*delta-prep)/1e6:+.3f}",
                )
            if q is not None:
                for calls in (q - 1, q):
                    print("  calls", calls, recommend(builds, trials, m, n, calls).name)


if __name__ == "__main__":
    compare(*load(Path(sys.argv[1] if len(sys.argv) > 1 else "results/samples.txt")))
