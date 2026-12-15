"""Four placements plus one constrained intermediate. No manual collectives."""
import os
import platform
import re

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_NUM_CPU_DEVICES"] = "2"

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jaxlib
import numpy as np


def center(x, b):
    t = x + b
    return t - jnp.max(t, axis=1, keepdims=True)


def check():
    print("Python", platform.python_version(), "jax", jax.__version__,
          "jaxlib", jaxlib.__version__, "NumPy", np.__version__)
    mesh = Mesh(np.array(jax.devices("cpu")), ("d",))
    if mesh.size != 2:
        raise RuntimeError("Run with two logical CPU devices in one fresh process.")
    print(mesh.devices)
    x = np.array([[-6, 0, -6, 2], [2, 3, -1, -3]], dtype=np.float32)
    b = np.array([1, -2, 2, -1], dtype=np.float32)
    expected = np.array([[-6, -3, -5, 0], [0, -2, -2, -7]], dtype=np.float32)
    print("X", x.tolist(), "b", b.tolist(), "T", (x + b).tolist())

    rows, cols = P("d", None), P(None, "d")
    # Repeat the fourth case with an extra requirement on T, leaving the
    # inputs and the external contract unchanged. No collective is specified.
    full = NamedSharding(mesh, P())

    def gather_t(x, b):
        t = jax.lax.with_sharding_constraint(x + b, full)
        return t - jnp.max(t, axis=1, keepdims=True)

    for label, fn, xs, bs, ys, predicted in (
        ("rows", center, rows, P(), rows, []),
        ("columns", center, cols, P("d"), cols, ["all-reduce"]),
        ("rows, replicated output", center, rows, P(), P(), ["all-gather"]),
        ("columns, replicated output", center, cols, P("d"), P(), ["all-reduce", "all-gather"]),
        ("columns, replicated T and output", gather_t, cols, P("d"), P(), ["all-gather"]),
    ):
        print(f"\n===== {label} =====", xs, bs, "->", ys)
        sx, sb, sy = (NamedSharding(mesh, p) for p in (xs, bs, ys))
        args = (jax.device_put(x, sx), jax.device_put(b, sb))
        # Placement and host retrieval are outside the compiled function.
        lowered = jax.jit(fn, in_shardings=(sx, sb), out_shardings=sy).lower(*args)
        run = lowered.compile()
        y = run(*args)
        np.testing.assert_array_equal(np.asarray(y), expected)
        assert y.sharding.is_equivalent_to(sy, ndim=2)
        for part in y.addressable_shards:
            a = np.asarray(part.data)
            np.testing.assert_array_equal(a, expected[part.index])
            print("device", part.device.id, "slice", part.index, "local", a.tolist())
        print("global", np.asarray(y).tolist(), "ok")
        print("\nStableHLO")
        print(lowered.as_text().strip())
        hlo = "\n".join(line.split(", metadata=")[0] for line in run.as_text().splitlines())
        print("\nOptimized HLO (source metadata omitted)")
        print(hlo)
        # Inspect opcodes, not names of values such as %all-reduce. These checks
        # capture this version's choices, not requirements on all compilers.
        ops = re.findall(r"\s(all-reduce|all-gather|reduce-scatter|all-to-all|collective-permute)\(", hlo)
        print("collectives", ops)
        assert ops == predicted, "Check this compiler's optimized HLO before using the old comparison"


if __name__ == "__main__":
    check()
