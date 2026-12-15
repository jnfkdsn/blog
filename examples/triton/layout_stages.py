"""Show the beginning of the Triton 3.8.0 NVIDIA TTGIR pipeline (sm_89)."""

import argparse
from pathlib import Path

from triton._C.libtriton import ir, nvidia, passes


def show(module, label):
    lines = str(module).splitlines()
    print(f"\n{label}")
    for line in lines:
        if (" = #ttg.blocked" in line or " = tt.load " in line
                or "tt.store " in line or " = ttg.convert_layout " in line):
            print(line.strip())


def trace(ttir):
    ctx = ir.context()
    ir.load_dialects(ctx)
    nvidia.load_dialects(ctx)
    module = ir.parse_mlir_module(str(ttir), ctx)

    pm = ir.pass_manager(ctx)
    passes.ttir.add_convert_to_ttgpuir(pm, "cuda:89", 4, 32, 1)
    pm.run(module, "initial")
    show(module, "1. Convert to TTGIR")

    pm = ir.pass_manager(ctx)
    passes.ttgpuir.add_coalesce(pm)
    pm.run(module, "coalesce")
    show(module, "2. Coalesce")

    pm = ir.pass_manager(ctx)
    passes.ttgpuir.add_f32_dot_tc(pm, True)
    nvidia.passes.ttnvgpuir.add_plan_cta(pm)
    pm.run(module, "before_propagation")
    show(module, "3. Before RemoveLayoutConversions")

    pm = ir.pass_manager(ctx)
    passes.ttgpuir.add_remove_layout_conversions(pm)
    pm.run(module, "propagate")
    show(module, "4. After RemoveLayoutConversions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ttir", type=Path, help="kernel.ttir from row_read or col_read")
    trace(parser.parse_args().ttir)
