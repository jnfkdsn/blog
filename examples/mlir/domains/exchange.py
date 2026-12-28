"""Separate CPU job. Never import the LLVM 20 Python bindings here."""
import argparse
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jaxlib
import numpy as np
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo as hlo

ROOT = Path(__file__).resolve().parent
TARGET = "1.10.0"


def run(a, v, axis, out):
    def plus(matrix, vector):
        return matrix + jax.lax.broadcast_in_dim(vector, matrix.shape, (axis,))

    expected = a + (v[:, None] if axis == 0 else v[None, :])
    lowered = jax.jit(plus).lower(a, v)
    module = lowered.compiler_ir(dialect="stablehlo")
    original = str(module)
    if a.shape == (2, 3):
        out["matrix.mlir"] = original
        out["generic.mlir"] = module.operation.get_asm(print_generic_op_form=True).rstrip() + "\n"
        bad = out["generic.mlir"].replace("array<i64: 1>", "array<i64: 0>")
        try:
            ir.Module.parse(bad, context=module.context).operation.verify()
        except ir.MLIRError as exc:
            if "size of operand dimension 0" not in str(exc):
                raise
            out["axis-error.txt"] = str(exc).strip() + "\n"
        else:
            raise RuntimeError("axis 0 should reject this length-3 vector")
    # Execute the original lowering separately from the reader of the artifact.
    actual = np.asarray(lowered.compile()(a, v))
    blob = hlo.serialize_portable_artifact(module, TARGET)
    with ir.Context() as reader:
        hlo.register_dialect(reader)
        decoded = hlo.deserialize_portable_artifact(reader, blob)
        decoded.operation.verify()
        if a.shape == (2, 3):
            out["restored.mlir"] = str(decoded)
        result, = hlo.eval_module(decoded, [ir.DenseElementsAttr.get(x) for x in (a, v)])
        received = np.asarray(result)
        np.testing.assert_array_equal(received, expected, strict=True)
        np.testing.assert_array_equal(actual, expected, strict=True)
        return f"{a.shape} dims=[{axis}] compiled={actual.tolist()} restored={received.tolist()}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    out = {}
    log = [f"jax={jax.__version__} jaxlib={jaxlib.__version__} backend={jax.default_backend()}",
           f"StableHLO current={hlo.get_current_version()} portable target={TARGET}"]
    for cols, axis in [(3, 1), (2, 1), (2, 0)]:
        a = np.arange(1, 2 * cols + 1, dtype=np.float32).reshape(2, cols)
        v = np.arange(1, a.shape[axis] + 1, dtype=np.float32) * 10
        log.append(run(a, v, axis, out))
    out["exchange.txt"] = "\n".join(log) + "\n"
    folder = ROOT / "runs" / "exchange"
    folder.mkdir(exist_ok=True, parents=True)
    for name, data in out.items():
        (folder / name).write_text(data)
        if args.compare and data != (ROOT / "results" / name).read_text():
            raise SystemExit(f"inspect {folder / name} against results/{name}")
    print(out["exchange.txt"], end="")


if __name__ == "__main__":
    main()
