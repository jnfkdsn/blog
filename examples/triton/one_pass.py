"""Run the canonicalizer on a minimal input using the Triton 3.8.0 wheel."""

from pathlib import Path
from triton._C.libtriton import ir, passes


if __name__ == "__main__":
    ctx = ir.context()
    ir.load_dialects(ctx)
    path = Path(__file__).with_name("fold_offset.mlir")
    module = ir.parse_mlir_module(str(path), ctx)
    pm = ir.pass_manager(ctx)
    passes.common.add_canonicalizer(pm)
    pm.run(module, "fold_offset")
    print(module)
