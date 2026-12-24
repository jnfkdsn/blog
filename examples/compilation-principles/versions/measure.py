"""Run locally with Python and GCC on Linux x86-64. Results are not timing tests."""

import ctypes as ct
from pathlib import Path
from random import Random
from statistics import median
from subprocess import run, check_output
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import os
import platform

from cases import CAL, HELD, WINDOWS, SAMPLES, SEED
from native import FLAGS, Plan, Ptr, build

Z = ct.c_size_t
P = ct.c_void_p
HERE = Path(__file__).resolve().parent


def summary(values):
    xs = sorted(values)
    return "/".join(f"{xs[i]:.1f}" for i in (3, 6, 9))


def trial(methods, rng, stream):
    values = {name: [] for name in methods}
    loops = 1
    # Warm all the same buffers. Choose one repetition count for all candidates.
    for fn in methods.values():
        fn(1)
    while True:
        elapsed = []
        for fn in methods.values():
            start = perf_counter_ns()
            fn(loops)
            elapsed.append(perf_counter_ns() - start)
        if min(elapsed) >= 1_000_000 or loops >= 2**20:
            break
        loops *= 2
    for i in range(SAMPLES):
        names = list(methods)
        rng.shuffle(names)
        for name in names:
            start = perf_counter_ns()
            methods[name](loops)
            ns = perf_counter_ns() - start
            values[name].append(ns / loops)
            print(i, name, loops, ns, file=stream)
    return values


def rows(lib, directory, stream):
    rng = Random(SEED)
    compiled = {}
    lib.init.argtypes = [Ptr, Ptr, Z, Z]
    lib.init.restype = None
    lib.correct.argtypes = [Ptr, Z, Z]
    lib.repeat.argtypes = [P, Z, Z, Z, Ptr, Ptr, Ptr]

    def setup(plan):
        if plan not in compiled:
            compiled[plan], prep = build(plan, directory)
            print("build", plan.name, prep, file=stream)
            print("build ms", plan.name, f"{prep/1e6:.2f}")
        return compiled[plan]

    winners = []
    for m, n in CAL + HELD:
        x, b, y = (ct.c_float * (m * n))(), (ct.c_float * n)(), (ct.c_float * (m * n))()
        lib.init(x, b, m, n)

        def method(fn):
            def call(repeats):
                if lib.repeat(fn, repeats, m, n, x, b, y):
                    raise RuntimeError("kernel guard")

            ct.memset(y, 0xFF, ct.sizeof(y))
            call(1)
            assert lib.correct(y, m, n)
            return call

        methods = {
            "save": method(setup(Plan(False, True, n))),
            "redo": method(setup(Plan(False, False, n))),
            "generic": method(setup(Plan(False, True))),
        }
        print("rows", m, n, file=stream)
        samples = trial(methods, rng, stream)
        best = min(("save", "redo"), key=lambda key: median(samples[key]))
        print(
            "cal" if (m, n) in CAL else "held",
            m,
            n,
            *(summary(samples[k]) for k in methods),
            "lower median",
            best,
        )
        if (m, n) in CAL:
            winners.append(best)
            if len(winners) == len(CAL):
                print("frozen vote", max(("save", "redo"), key=winners.count))
    for flag in (True, False):
        # Inspect actual machine instructions from the measured dynamic library.
        p = Plan(False, flag, 17)
        listing = check_output(
            [
                "objdump",
                "-d",
                "-Mintel",
                "--no-show-raw-insn",
                "--disassemble=" + p.name,
                directory / (p.name + ".so"),
            ],
            text=True,
        )
        body = listing[listing.index("<" + p.name + ">:") :].split("\n\n")[0]
        Path("runs", p.name + ".txt").write_text(
            "\n".join(s.rstrip() for s in body.splitlines()) + "\n"
        )


def windows(lib, stream):
    rng = Random(SEED)
    n, k = 4096, 2048
    raw = list(range(n))
    l, r = (ct.c_float * k)(*raw[:k]), (ct.c_float * (n - k))(*raw[k:])
    scratch = (ct.c_float * n)()
    lib.batch.argtypes = [P, Z, Z, Z, Ptr, Ptr, ct.POINTER(Z), Z, Ptr, Ptr]
    lib.batch.restype = None
    for q, percent in WINDOWS:
        # Cross the join by 1..16 columns or stay entirely on alternating sides.
        starts = [
            k - 1 - i % 16 if i < q * percent // 100 else (i % 2) * k + (i * 97) % (k - 16)
            for i in range(q)
        ]
        rng.shuffle(starts)
        a = (Z * q)(*starts)
        ref = [v for start in starts for v in raw[start : start + 17]]
        out = (ct.c_float * len(ref))()

        def method(fn):
            def call(repeats):
                lib.batch(fn, repeats, n, k, l, r, a, q, out, scratch)

            ct.memset(out, 0xFF, ct.sizeof(out))
            call(1)
            assert list(out) == ref
            return call

        print("windows", q, percent, file=stream)
        values = trial(
            {"direct": method(lib.direct), "packed": method(lib.packed)}, rng, stream
        )
        print("windows", q, percent, *(summary(xs) for xs in values.values()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    print(
        platform.machine(),
        platform.python_version(),
        check_output(["gcc", "-dumpfullversion"], text=True).strip(),
        *FLAGS,
        "CPU",
        cpu,
    )
    print(
        next(
            s.strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in s
        )
    )
    print("samples", SAMPLES, "order seed", SEED, "ns/call sorted [3,6,9] of 13 (zero-based)")
    print("rows: M N | fixed save | fixed redo | generic save")
    Path("runs").mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp, Path("runs/samples.txt").open("w") as stream:
        directory = Path(tmp)
        path = directory / "driver.so"
        run(
            ["gcc", *FLAGS, "-shared", HERE / "driver.c", HERE / "windows.c", "-o", path],
            check=True,
        )
        lib = ct.CDLL(str(path))
        rows(lib, directory, stream)
        print("windows: Q cross% | direct | packed")
        windows(lib, stream)
