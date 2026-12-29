"""Chapters 66 & 68. Run this script in a fresh process with Triton 3.8.0."""
import argparse
import itertools
import os
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

# Never populate the user's cache with a kernel built by the changed pipeline.
cache = tempfile.TemporaryDirectory()
os.environ.update(TRITON_ALWAYS_COMPILE="1", TRITON_CACHE_DIR=cache.name)

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton._C.libtriton import passes

OUT = Path(__file__).resolve().parent / "runs" / "tiles"
@triton.jit
def copy_tile(src, dst, valid_cols, TRANSPOSE: tl.constexpr):
    i = tl.arange(0, 32)[:, None]
    j = tl.arange(0, 32)[None, :]
    if TRANSPOSE:
        offset = i + 32 * j
    else:
        offset = 32 * i + j
    value = tl.load(src + offset, mask=j < valid_cols, other=0.)
    tl.store(dst + 32 * i + j, value)


def check_owners(ttgir):
    # Read the two actual blocked encodings and enumerate via the native layout binding.
    from triton._C.libtriton import gluon_ir, ir, nvidia
    from triton.experimental.gluon.language import BlockedLayout
    from triton.tools import LinearLayout

    ctx = ir.context()
    ir.load_dialects(ctx)
    nvidia.load_dialects(ctx)
    builder = gluon_ir.GluonOpBuilder(ctx)
    layouts = dict(re.findall(r"^(#\w+) = #ttg.blocked<(.+)>$", ttgir, re.M))
    for op, expected in [("tt.load", [(0, 16), (1, 0)]), ("tt.store", [(0, 8), (0, 1)])]:
        line = next(line for line in ttgir.splitlines() if op in line)
        encoding = layouts[re.search(r", (#\w+)>", line)[1]]
        fields = [list(map(int, x.split(","))) for x in re.findall(r"\[([0-9, ]+)\]", encoding)]
        ll = builder.to_linear_layout(BlockedLayout(*fields)._to_ir(builder), [32, 32])
        bases = [("register", ll.reg_bases), ("lane", ll.lane_bases),
                 ("warp", ll.warp_bases), ("block", ll.block_bases)]
        layout = LinearLayout.from_bases(bases, ["i", "j"], [32, 32])
        assert len(ll.reg_bases) == 3
        owners = {}
        for indices in itertools.product(*(range(1 << len(b)) for _, b in bases)):
            inputs = dict(zip((key for key, _ in bases), indices))
            pos = layout.apply(inputs)
            key = pos["i"], pos["j"]
            assert key not in owners
            owners[key] = inputs["warp"], inputs["lane"]
        assert len(owners) == 1024
        actual = [owners[1, 2], owners[0, 4]]
        assert actual == expected
        print(op, "1024 unique coordinates, (warp,lane) at (1,2) and (0,4)", actual)



def compile_tile(name, transpose, *, aligned_src=True):
    sig = {"src": "*fp32", "dst": "*fp32", "valid_cols": "i32", "TRANSPOSE": "constexpr"}
    aligned = (0, 1) if aligned_src else (1,)
    attrs = {(arg,): [["tt.divisibility", 16]] for arg in aligned}
    src = ASTSource(copy_tile, sig, constexprs={"TRANSPOSE": transpose}, attrs=attrs)
    kernel = triton.compile(src, target=GPUTarget("cuda", 89, 32),
                            options={"num_warps": 4, "num_stages": 1})
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("source", "ttir", "ttgir", "llir", "ptx"):
        text = kernel.asm[ext].replace(str(Path(__file__).resolve()), "tiles.py")
        if ext == "ptx":
            # The trailing DWARF sections encode the local working directory.
            text = re.split(r"^\s*\.section\s+\.debug_", text, maxsplit=1, flags=re.M)[0].rstrip() + "\n"
        (out / ("kernel." + ext)).write_text(text)
    assert kernel.asm["cubin"].startswith(b"\x7fELF")
    code = kernel.asm["ptx"]
    print(name, "conversions", kernel.asm["ttgir"].count("ttg.convert_layout"),
          "shared", kernel.metadata.shared, "bytes",
          "ld.global", code.count("ld.global"), "st.global", code.count("st.global"))
    return kernel


def variants():
    if triton.__version__ != "3.8.0":
        raise RuntimeError("This experiment requires Triton 3.8.0")
    compile_tile("row", False)
    normal = compile_tile("normal", True)
    check_owners(normal.asm["ttgir"])
    skipped = []
    # Disable one pass registration, scoped to the second transpose compilation.
    with patch.object(passes.ttgpuir, "add_coalesce", lambda pm: skipped.append("coalesce")):
        plain = compile_tile("plain", True)
    assert skipped == ["coalesce"]
    assert normal.asm["ttir"] == plain.asm["ttir"]
    assert normal.asm["ttgir"] != plain.asm["ttgir"]
    assert normal.asm["cubin"] != plain.asm["cubin"]
    return {"normal": normal, "plain": plain}


def device(kernels):
    import torch

    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Keep the target fixed at sm_89")
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    src = torch.arange(1024, device="cuda", dtype=torch.float32) + 1
    before = src.clone()
    buffers = {k: torch.empty_like(src) for k in kernels}
    assert all(x.data_ptr() % 16 == 0 for x in [src, *buffers.values()])

    def invoke(k, cols):
        kernels[k][(1, 1, 1)](src, buffers[k], cols)

    for cols in range(33):
        ref = before.view(32, 32).T.contiguous()
        ref[:, cols:] = 0
        for k, dst in buffers.items():
            dst.fill_(-1)
            invoke(k, cols)
            assert torch.equal(dst, ref.flatten()) and torch.equal(src, before)
    print("checked 0..32 columns, both kernels, 1024 elements each")

    cols, batch = 31, 128
    graphs = {}
    for k in kernels:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(batch):
                invoke(k, cols)
        graphs[k] = g
    for _ in range(24):
        for g in graphs.values():
            g.replay()
    torch.cuda.synchronize()
    rows = ["round first normal_us plain_us"]
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(40):
        order = list(graphs)[::1 if i % 2 == 0 else -1]
        elapsed = {}
        for k in order:
            start.record()
            graphs[k].replay()
            end.record()
            end.synchronize()
            elapsed[k] = start.elapsed_time(end) * 1000 / batch
        rows.append(f"{i} {order[0]} {elapsed['normal']:.6f} {elapsed['plain']:.6f}")
    ref = before.view(32, 32).T.contiguous()
    ref[:, cols:] = 0
    assert all(torch.equal(x, ref.flatten()) for x in buffers.values())
    assert torch.equal(src, before)
    (OUT / "times.txt").write_text("\n".join(rows) + "\n")
    print("40 pairs of graph replays, 128 launches per graph, valid_cols=31")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", action="store_true", help="also run the transposes on CUDA")
    args = p.parse_args()
    programs = variants()
    if args.device:
        device(programs)
