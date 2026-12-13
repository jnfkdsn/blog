"""Block semantics on CPU. One deliberately incorrect program, then a legal reduction."""
import numpy as np
import tvm
from tvm import tir
from tvm.script import tir as T

from loops import Matmul, TARGET, reject, tiled


@T.prim_func
def two_ends(A: T.Buffer((8,), "float32"), B: T.Buffer((4,), "float32")):
    for i in range(4):
        with T.block("pair"):
            vi = T.axis.spatial(4, i)
            B[vi] = A[vi] + A[vi + 4]


def run(mod, expected):
    out = tvm.nd.array(np.full_like(expected, np.nan))
    tir.build(mod, target=TARGET)["main"](tvm.nd.array(a), tvm.nd.array(b), out)
    np.testing.assert_array_equal(out.numpy(), expected)
    print("C[0,1] =", out.numpy()[0, 1])


if __name__ == "__main__":
    print(tvm.__version__, tvm.support.libinfo()["GIT_COMMIT_HASH"])
    rng = np.random.default_rng(4)
    a, b = [rng.integers(-4, 5, size=(32, 32)).astype("float32") for _ in range(2)]
    a[0] = 0
    a[0, :3], b[:3, 1] = [1, -2, 3], [0, -1, 2]
    print("[1] Original")
    print(tir.transform.LowerInitBlock()(Matmul).script())
    run(Matmul, a @ b)
    print("[2] Intentionally incorrect declaration")
    source = Matmul.script().replace('"SSR"', '"SSS"')
    assert '"SSS"' in source
    wrong = tvm.script.from_source(source)
    print(tir.transform.LowerInitBlock()(wrong).script())
    run(wrong, a[:, -1:] * b[-1:, :])  # Predict the bug, not the matrix product.
    print("[3] Region covering two reads")
    print(two_ends.script())
    print("[4] Decomposition and cache reads")
    s, block, (_, _, k, ji) = tiled(8)
    reject("init inside k", lambda: s.decompose_reduction(block, ji))
    s, block, (_, _, k, _) = tiled(8)
    s.decompose_reduction(block, k)
    print("reads", [r.buffer.name for r in s.get(block).reads])
    reject("cache_read 0", lambda: s.cache_read(block, 0, "global"))
    s, block, (_, _, k, _) = tiled(8)
    s.decompose_reduction(block, k)
    s.cache_read(block, "A", "global")
    print(s.mod.script())
    run(s.mod, a @ b)
    print("[5] Four partial sums")
    s = tir.Schedule(Matmul)
    i, j, k = s.get_loops(s.get_block("C"))
    ko, ki = s.split(k, factors=[4, 8])
    partial = s.rfactor(ko, 2)
    s.parallel(s.get_loops(partial)[2])
    print(s.mod.script())
    run(s.mod, a @ b)
