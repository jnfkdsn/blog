"""Replay recorded observations, or execute fresh MLIR libraries with --build."""
import argparse
import json
import math
from pathlib import Path
from random import Random

import reference as ref

HERE = Path(__file__).resolve().parent
GROUPS = {
    "soft": ("whole", "scratch", "borrow", "redo", "both"),
    "panel": ("plain", "single", "pair", "columns"),
    "round": ("plain", "single", "pair", "columns"),
    "head": ("full", "stream", "table")
}


def reference(group, args):
    if group == "soft":
        return ref.soft(*args)
    if group == "head":
        return ref.attention(*args)
    return (ref.panel(*args),)


def check(name, actual, expected):
    count = 2 if name in ("both", "table") else 1
    assert len(actual) == count
    tol = 0 if name in GROUPS["panel"] else 2e-5
    error = 0.
    for got, want in zip(actual, expected):
        assert len(got) == len(want)
        for x, y in zip(got, want):
            assert math.isfinite(x) and abs(x - y) <= tol, (name, x, y)
            error = max(error, abs(x - y))
    return error


def demonstrations(run=None):
    calls, requests = [], []
    if run is None:
        data = iter((HERE / "results/calls.txt").read_text().splitlines())
    for group, args in ref.examples():
        expected = reference(group, args)
        for name in GROUPS[group]:
            if run:
                values, sizes = run(name, args)
                requests.append(f"{group} {name} {sizes}")
            else:
                tag, impl, raw = next(data).split(" ", 2)
                assert (group, name) == (tag, impl)
                values = json.loads(raw)
            check(name, values, expected)
            calls.append(f"{group} {name} {json.dumps(values)}")
    if run is None:
        assert not list(data)
        recorded = (HERE / "results/requests.txt").read_text().splitlines()
    else:
        import build
        build.stage("calls.txt", "\n".join(calls))
        build.stage("requests.txt", "\n".join(requests))
        recorded = requests
    expected_requests = {"whole": [124, 76], "scratch": [20], "full": [60], "stream": [8]}
    assert recorded == [f"{g} {f} {expected_requests.get(f, [])}"
                        for g, names in GROUPS.items() for f in names]
    print(len(calls), "calls and request lists checked", "(native)" if run else "(records)")


def guards():
    invalid = [(ref.soft_input, (1, 0, [])), (ref.soft_input, (1, 1, [math.nan])),
               (ref.soft_input, (1, 1, [math.inf])), (ref.soft_input, (2, 1, [0.])),
               (ref.matrix_input, (2, [1]*4, [2]*4, [0]*8)),
               (ref.head_input, ([0]*4, [], [], [], [0], 0)),
               (ref.head_input, ([0]*4, [], [], [], [1], 1)),
               (ref.head_input, ([0]*4, [0]*4, [1, 2], [2], [1], 1))]
    for fn, args in invalid:
        try:
            fn(*args)
        except ValueError:
            continue
        raise AssertionError(args)
    print(len(invalid), "invalid inputs rejected before the ABI")


def variations(run):
    rng = Random(71)

    def exercise(group, cases):
        peak = 0.
        for args in cases:
            expected = reference(group, args)
            for name in GROUPS[group]:
                values, _ = run(name, args)
                peak = max(peak, check(name, values, expected))
        print(group, len(cases), "inputs,", len(cases)*len(GROUPS[group]),
              "native calls, largest absolute error", format(peak, ".7g"))

    def numbers(n):
        return [rng.uniform(-2, 2) for _ in range(n)]

    exercise("soft", [ref.soft_input(r, n, numbers(r*n))
                      for r in (0, 1, 5) for n in (1, 2, 3, 16, 17, 127, 257)] +
             [ref.soft_input(1, 2, [-1000000, 1000000])])
    exercise("panel", [ref.matrix_input(k, numbers(2*k), numbers(4*k), numbers(8))
                       for k in (*range(18), 31, 32, 127, 128)])
    cases = []
    for n in (0, 1, 2, 5, 8, 17):
        q, k, v = numbers(4*(n+1)), numbers(4*n), numbers(2*n)
        for mask in ([0]*n, [1]*n, [int(j % 3 == 2) for j in range(n)]):
            for width in (1, 2, 3, 8, 19):
                cases.append(ref.head_input(q, k, v, mask, list(range(n+1)), width))
    cases.append(ref.head_input([], [1]*4, [2, 3], [1], [], 1))
    exercise("head", cases)


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    guards()
    if not args.build:
        if args.compare:
            parser.error("--compare requires --build")
        demonstrations()
        return
    import build
    import execute
    lib = execute.load(build.build())

    def run(name, args):
        return execute.invoke(lib, name, args)

    demonstrations(run)
    variations(run)
    import contrast
    print(contrast.contrasts(lib))
    if args.compare:
        build.compare()


if __name__ == "__main__":
    main()
