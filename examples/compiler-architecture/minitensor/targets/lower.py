"""Lower the same row-parallel MLIR into native objects and outlined GPU kernels."""
import re
from subprocess import run


def loops(r, name):
    m, k, n, t = r.m, r.k, r.n, r.threads
    out = f"memref<{m}x{n}xf32>"
    at = {"dot":(f"memref<{m}x{k}xf32>", f"memref<{k}x{n}xf32>"),
          "post":(out, f"memref<{n}xf32>")}
    a, b = at[name]
    if name == "dot":
        expr = f"""%k = arith.constant {k} : index
        %r = scf.for %p = %lo to %k step %step iter_args(%sum = %zero) -> f32 {{
          %x = memref.load %a[%i, %p] : {a}
          %w = memref.load %b[%p, %j] : {b}
          %v = arith.mulf %x, %w : f32
          %s = arith.addf %sum, %v : f32
          scf.yield %s : f32
        }}"""
    else:
        expr = f"""%c = memref.load %a[%i, %j] : {a}
        %bias = memref.load %b[%j] : {b}
        %z = arith.addf %c, %bias : f32
        %neg = arith.cmpf olt, %z, %zero : f32
        %r = arith.select %neg, %zero, %z : f32"""
    return f"""func.func @{name}(%a: {a}, %b: {b}, %y: {out}) attributes {{llvm.emit_c_interface}} {{
  %lo = arith.constant 0 : index
  %step = arith.constant 1 : index
  %rows = arith.constant {m} : index
  %cols = arith.constant {n} : index
  %threads = arith.constant {t} : index
  %zero = arith.constant 0.0 : f32
  scf.parallel (%i) = (%lo) to (%rows) step (%step) {{
    scf.parallel (%j) = (%lo) to (%threads) step (%step) {{
      %valid = arith.cmpi ult, %j, %cols : index
      scf.if %valid {{
        {expr}
        memref.store %r, %y[%i, %j] : {out}
      }}
      scf.reduce
    }}
    scf.reduce
  }}
  return
}}
"""


def emit(folder, r, name, device):
    dest = folder/name
    dest.mkdir()
    def call(*args):
        run(args, check=True, cwd=dest)

    (dest/"loops.mlir").write_text(loops(r,name))
    call("mlir-opt", "loops.mlir", "--convert-scf-to-cf", "--convert-cf-to-llvm",
         "--convert-arith-to-llvm", "--finalize-memref-to-llvm",
         "--convert-func-to-llvm", "--reconcile-unrealized-casts", "-o", "cpu.mlir")
    call("mlir-translate", "--mlir-to-llvmir", "cpu.mlir", "-o", "cpu.ll")
    call("llc", "--fp-contract=off", "-O2", "-filetype=obj", "-relocation-model=pic",
         "cpu.ll", "-o", "cpu.o")
    if not device:
        return ""
    call("mlir-opt", "loops.mlir", "--gpu-map-parallel-loops", "--convert-parallel-loops-to-gpu",
         "--lower-affine", "--canonicalize", "--gpu-launch-sink-index-computations",
         "--gpu-kernel-outlining", "-o", "outline.mlir")
    outline = (dest/"outline.mlir").read_text()
    launch, = [line for line in outline.splitlines() if "gpu.launch_func" in line]
    # Pinned MLIR 20 printer. Refuse a changed launch ABI rather than guessing it.
    if re.findall(r"%arg\d+", launch) != ["%arg0","%arg1","%arg2"]:
        raise ValueError("unexpected launch signature: " + launch)
    for kind,size in (("block",r.threads),("grid",r.m)):
        if f"known_{kind}_size = array<i32: {size}, 1, 1>" not in outline:
            raise ValueError(f"expected {kind} dimension {size}")
    call("mlir-opt", "outline.mlir", "--nvptx-fma-level=0",
         "--gpu-lower-to-nvvm-pipeline=cubin-chip=sm_80 cubin-features=+ptx70 "
         "cubin-format=isa opt-level=2 kernel-bare-ptr-calling-convention=true",
         "-o", "isa.mlir")
    # Extract the one assembly string in this pinned pipeline's GPU binary.
    data, = re.findall(r'assembly = "((?:[^"\\]|\\.)*)"', (dest/"isa.mlir").read_text())
    ptx = re.sub(r'\\([0-9a-fA-F]{2}|.)',
                 lambda x: chr(int(x[1],16)) if len(x[1])==2 else x[1], data).removesuffix("\0")
    if (f".entry {name}_kernel(" not in ptx or ptx.count(".param .u64 .ptr") != 3
            or ".ftz." in ptx or re.search(r"\b(fma|mad)\.[\w.]*f32",ptx)):
        raise ValueError("unexpected PTX interface or arithmetic")
    # Spell out round-to-nearest on this backend's separate FP32 add and mul.
    # No permissive contraction at the final assembly stage.
    (dest/"raw.ptx").write_text(ptx)
    ptx = re.sub(r"\b(add|mul)\.f32\b", r"\1.rn.f32", ptx)
    (dest/"kernel.ptx").write_text(ptx)
    return ptx
