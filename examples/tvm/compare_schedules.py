"""Compare schedules for the SAME Matmul in one process. LLVM CPU, TVM v0.20.0."""
import os
import platform
import re
from tempfile import TemporaryDirectory

import numpy as np
import tvm
from tvm import meta_schedule as ms, tir

import loops
import selection


def columns(width):
    s = tir.Schedule(loops.Matmul)
    block = s.get_block("C")
    i, j, k = s.get_loops(block)
    parts = s.sample_perfect_tile(j, n=2, max_innermost_factor=16,
                                  decision=[32 // width, width])
    jo, ji = s.split(j, factors=parts)
    s.reorder(i, jo, k, ji)
    s.vectorize(ji)
    s.decompose_reduction(block, k)
    # Match the earlier handwritten version, including its init loop.
    assert tvm.ir.structural_equal(s.mod, loops.vectorized(width).mod)
    return s


def vector_only():
    s, _, (_, _, _, inner) = loops.tiled(8)
    s.vectorize(inner)
    return s.mod


def measure(candidates):
    dev = tvm.cpu()
    rng = np.random.default_rng(5)
    a, b = [rng.normal(size=(32, 32)).astype("float32") for _ in range(2)]
    reference = a @ b
    out = tvm.nd.empty((32, 32), "float32", dev)
    args = tvm.nd.array(a, dev), tvm.nd.array(b, dev), out
    timers = {}
    for name, mod in candidates.items():
        print("\n", name, "input to tir.build")
        print(mod.script())
        lib = tir.build(mod, target=loops.TARGET)
        out.copyfrom(np.full_like(reference, np.nan))
        lib["main"](*args)
        result = out.numpy()
        np.testing.assert_allclose(result, reference, rtol=1e-4, atol=1e-5)
        print("max absolute error", np.max(np.abs(result - reference)))
        llvm = lib.get_source("ll")
        print("LLVM multiply-add intrinsics", sorted(set(re.findall(
            r"@llvm[.](?:fmuladd|fma)[.][a-z0-9]+", llvm))))
        timers[name] = lib.time_evaluator("main", dev, number=100, repeat=1, min_repeat_ms=15)

    times = {name: [] for name in timers}
    for _ in range(9):
        for name in rng.permutation(list(timers)):
            times[name].append(timers[name](*args).mean * 1e6)
    print("\nSame-process measurements in microseconds per call")
    print("candidate median nine batches (randomized order within each round)")
    for name, values in times.items():
        print(f"{name:12} {np.median(values):6.3f}  ", *(f"{v:.3f}" for v in values))


if __name__ == "__main__":
    assert os.environ.get("TVM_NUM_THREADS") == "1", "Set TVM_NUM_THREADS=1"
    assert loops.TARGET == selection.TARGET
    assert tvm.ir.structural_equal(loops.Matmul, selection.Matmul)
    with TemporaryDirectory() as directory:
        db = selection.sample_eight(directory)
        best = ms.tir_integration.compile_tir(db, loops.Matmul, loops.TARGET)
        assert best is not None
    info = tvm.support.libinfo()
    print("[comparison]", tvm.__version__, info["GIT_COMMIT_HASH"], info["LLVM_VERSION"])
    print(platform.machine(), loops.TARGET, "TVM_NUM_THREADS=1")
    print("Width 8 trace", columns(8).trace)
    measure({
        "original": loops.Matmul,
        "reorder8": loops.tiled(8)[0].mod,
        "vector8": vector_only(),
        **{f"width{w}": columns(w).mod for w in (2, 4, 8, 16)},
        "fresh_search": best.mod,
    })
