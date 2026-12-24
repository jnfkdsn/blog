"""TVM 0.20.0. Keep the block definition, change the loops around it."""
import numpy as np
import tvm
from tvm import tir
from tvm.script import ir as I, tir as T
from matrix import example, reference


@I.ir_module
class Scores:
    @T.prim_func
    def main(A: T.Buffer((3, 7), "float32"),
             W: T.Buffer((7, 17), "float32"),
             b: T.Buffer((17,), "float32"),
             t: T.Buffer((3, 17), "float32")):
        T.func_attr({"tir.noalias": True})
        X = T.alloc_buffer((3, 17), "float32")
        for i, j, r in T.grid(3, 17, 7):
            with T.block("dot"):
                vi, vj, vr = T.axis.remap("SSR", [i, j, r])
                with T.init():
                    X[vi, vj] = T.float32(0)
                X[vi, vj] = X[vi, vj] + A[vi, vr] * W[vr, vj]
        for i, j in T.grid(3, 17):
            with T.block("bias"):
                vi, vj = T.axis.remap("SS", [i, j])
                t[vi, vj] = X[vi, vj] + b[vj]


def check(module, label):
    print("\n", label)
    print(module.script())
    lib = tir.build(module, target="llvm -num-cores=2")
    inputs = example()
    args = [tvm.nd.array(np.array(x, dtype="float32")) for x in inputs]
    out = tvm.nd.array(np.full((3, 17), np.nan, dtype="float32"))
    lib["main"](*args, out)
    np.testing.assert_array_equal(out.numpy(), reference(*inputs))
    print("51 scores agree. t[0,16] =", out.numpy()[0, 16])


if __name__ == "__main__":
    print(tvm.__version__, tvm.support.libinfo()["GIT_COMMIT_HASH"])
    check(Scores, "original")
    sch = tir.Schedule(Scores)
    block = sch.get_block("dot")
    i, j, r = sch.get_loops(block)
    q, u = sch.split(j, factors=[None, 16])
    sch.reorder(i, q, r, u)
    check(sch.mod, "tiled")
    sch.parallel(i)
    sch.decompose_reduction(block, r)
    check(sch.mod, "parallel rows, separate initialization")
    bad = tir.Schedule(Scores)
    _, _, reduction = bad.get_loops(bad.get_block("dot"))
    try:
        bad.parallel(reduction)
    except tir.ScheduleError as error:
        print("parallel(r) rejected")
        print(str(error).split("Error message:")[-1].strip())
    else:
        raise AssertionError("expected a scheduling error")
