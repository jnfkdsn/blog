"""Inspect one TensorIR matmul under TVM v0.20.0. No tuning or device required beyond LLVM CPU."""
import numpy as np
import tvm
from tvm import tir
from tvm.script import ir as I, tir as T

TARGET = "llvm -num-cores=1"


@I.ir_module
class Matmul:
    @T.prim_func
    def main(A: T.Buffer((32, 32), "float32"),
             B: T.Buffer((32, 32), "float32"),
             C: T.Buffer((32, 32), "float32")):
        T.func_attr({"tir.noalias": True})
        for i, j, k in T.grid(32, 32, 32):
            with T.block("C"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    C[vi, vj] = T.float32(0)
                C[vi, vj] = C[vi, vj] + A[vi, vk] * B[vk, vj]


def tiled(width):
    sch = tir.Schedule(Matmul)
    block = sch.get_block("C")
    i, j, k = sch.get_loops(block)
    jo, ji = sch.split(j, factors=[None, width])
    sch.reorder(i, jo, k, ji)
    return sch, block, (i, jo, k, ji)


def vectorized(width):
    sch, block, (_, _, k, ji) = tiled(width)
    sch.vectorize(ji)
    sch.decompose_reduction(block, k)
    return sch


def reject(operation, change):
    try:
        change()
    except tir.ScheduleError as err:
        print("Rejected", operation)
        print(str(err).split("Error message:")[-1].strip())
    else:
        raise AssertionError(operation)


@tvm.instrument.pass_instrument
class Observe:
    def __init__(self, stage):
        self.stage = stage
        self.seen = False

    def run_after_pass(self, mod, info):
        if (self.stage, info.name) in {
            ("tir.VectorizeLoop", "tir.FlattenBuffer"),
            ("tir.CompactBufferAllocation", "tir.PlanAndUpdateBufferAllocationLocation"),
        }:
            print(info.name)
            print(mod.script())
        if info.name == self.stage:
            self.seen = True
            print(info.name)
            print(mod.script())


def build(mod, stage=None):
    print("Input to tir.build")
    print(mod.script())
    obs = Observe(stage)
    with tvm.transform.PassContext(instruments=[obs]):
        lib = tir.build(mod, target=TARGET)
    assert not stage or obs.seen
    c = tvm.nd.array(np.full_like(a, np.nan))
    lib["main"](tvm.nd.array(a), tvm.nd.array(b), c)
    np.testing.assert_array_equal(c.numpy(), a @ b)
    print("All 1024 elements agree. C[0,1] =", c.numpy()[0, 1])
    if stage == "tir.VectorizeLoop":
        lines = lib.get_source("ll").splitlines()
        for pattern in ("load <8 x float>", "call <8 x float> @llvm.fmuladd.v8f32",
                        "call <4 x float> @llvm.fmuladd.v4f32", "call float @llvm.fmuladd.f32"):
            example = next((s.strip() for s in lines if pattern in s), None)
            if example:
                print("LLVM example:", example)
        print("First LLVM vector store:",
              next((s.strip() for s in lines if "store <" in s), None))


if __name__ == "__main__":
    print("TVM", tvm.__version__, tvm.support.libinfo()["GIT_COMMIT_HASH"])
    rng = np.random.default_rng(4)
    a, b = [rng.integers(-4, 5, size=(32, 32)).astype("float32") for _ in range(2)]
    a[0] = 0
    a[0, :3], b[:3, 1] = [1, -2, 3], [0, -1, 2]
    print("[1] Original")
    build(Matmul)
    print("[2] Only initialization separated")
    raw = tir.Schedule(Matmul)
    block = raw.get_block("C")
    raw.decompose_reduction(block, raw.get_loops(block)[2])
    build(raw.mod)
    for width in (4, 8, 7, 6):
        print("\n[3] width", width)
        sch = vectorized(width)
        print(sch.trace)
        build(sch.mod, "tir.VectorizeLoop")
    print("\n[4] Schedule diagnostics")
    sch, block, (i, jo, k, ji) = tiled(8)
    reject("parallel(k)", lambda: sch.parallel(k))
    sch, block, (i, jo, k, ji) = tiled(8)
    sch.decompose_reduction(block, k)
    reject("vectorize after decompose", lambda: sch.vectorize(ji))

    for level in range(3):
        print("\n[5] A cache at", ("i", "jo", "k")[level])
        sch, block, loops = tiled(8)
        producer = sch.cache_read(block, 0, "global")
        sch.compute_at(producer, loops[level])
        build(sch.mod, "tir.CompactBufferAllocation")
    print("\n[5b] B cache at k")
    sch, block, (_, _, k, _) = tiled(8)
    producer = sch.cache_read(block, 1, "global")
    sch.compute_at(producer, k)
    build(sch.mod, "tir.CompactBufferAllocation")
    for level in (1, 2):
        print("\n[6] C writeback at", ("i", "jo", "k")[level])
        sch, block, loops = tiled(8)
        writeback = sch.cache_write(block, 0, "local")
        sch.reverse_compute_at(writeback, loops[level])
        build(sch.mod, "tir.CompactBufferAllocation")
