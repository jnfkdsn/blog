"""Save comparable MLIR and verify every step of a native Triton pipeline."""
import subprocess


def clean(source, dest):
    from triton._C.libtriton import ir, nvidia
    ctx = ir.context()
    ir.load_dialects(ctx)
    nvidia.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(source.resolve()), ctx)
    mod.context = ctx
    dest.write_text(mod.str_nodebug())


def native(opt, src, dest, flags):
    cmd = [str(opt.resolve()), str(src.resolve()), *flags, "--verify-each"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dest.with_suffix(".log.txt").write_text(proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    dest.write_text(proc.stdout)
