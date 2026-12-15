"""Compare Gluon input/output layouts, real IR, shared use and optional GPU results."""
import argparse
import json
import os
from pathlib import Path
import triton
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout
from triton.experimental.gluon._runtime import GluonASTSource

HERE = Path(__file__).resolve().parent


@gluon.jit
def copy(x, y, n, IN: gl.constexpr, OUT: gl.constexpr):
    base = gl.program_id(0) * 128
    i = base + gl.arange(0, 128, layout=IN)
    v = gl.load(x + i, i < n, other=0)
    v = gl.convert_layout(v, OUT)
    j = base + gl.arange(0, 128, layout=OUT)
    gl.store(y + j, v, j < n)


@gluon.jit
def wrong_address_layout(x, y, n, IN: gl.constexpr, OUT: gl.constexpr):
    i = gl.arange(0, 128, layout=IN)
    v = gl.load(x + i, i < n, other=0)
    v = gl.convert_layout(v, OUT)
    gl.store(y + i, v, i < n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE.parent / 'runs/explicit_layouts')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output-spt', type=int, default=1, choices=[1, 2, 4])
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR', str(HERE.parent / '.cache/explicit_layouts'))
    if triton.__version__ != '3.8.0': raise RuntimeError('Use Triton 3.8.0')
    a = BlockedLayout([4], [32], [1], [0])
    b = BlockedLayout([args.output_spt], [32], [1], [0])
    target = GPUTarget('cuda', 89, 32); backend = CUDABackend(target)
    options = backend.parse_options({'num_warps': 1})
    signature = {'x': '*fp32', 'y': '*fp32', 'n': 'i32', 'IN': 'constexpr', 'OUT': 'constexpr'}
    rows = []
    for name, src_layout, dst_layout in [('AA', a, a), ('BB', b, b), ('AB', a, b), ('bad', a, b)]:
        if name == 'bad' and a == b: continue
        folder = args.output / name; folder.mkdir(exist_ok=True)
        source = GluonASTSource(wrong_address_layout if name == 'bad' else copy,
                                signature, constexprs={'IN': src_layout, 'OUT': dst_layout},
                                attrs={(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]})
        ctx = ir.context(); ir.load_dialects(ctx); backend.load_dialects(ctx)
        try:
            module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
            (folder / 'frontend.mlir').write_text(module.str_nodebug() + '\n')
            kernel = triton.compile(source, target=target, options={'num_warps': 1})
        except Exception as exc:
            if name != 'bad': raise
            errors = []; cause = exc
            while cause is not None: errors.append(str(cause)); cause = cause.__cause__
            (folder / 'error.txt').write_text('\n'.join(errors) + '\n')
            rows.append({'case': name, 'rejected': True}); continue
        if name == 'bad': raise AssertionError('Mismatched store layout must be rejected')
        for ext in ['ttgir', 'llir', 'ptx']:
            (folder / f'kernel.{ext}').write_text(kernel.asm[ext])
        parsed = ir.parse_mlir_module(str((folder / 'kernel.ttgir').resolve()), ctx)
        parsed.context = ctx
        (folder / 'kernel.mlir').write_text(parsed.str_nodebug() + '\n')
        tests = []
        if args.check:
            import torch
            for n in [1, 37, 128, 129, 257]:
                x = torch.arange(n, device='cuda', dtype=torch.float32) * 3 - 7
                y = torch.full((n + 16,), -91, device='cuda', dtype=torch.float32)
                kernel[(triton.cdiv(n, 128), 1, 1)](x, y, n)
                torch.cuda.synchronize()
                assert torch.equal(y[:n], x) and torch.all(y[n:] == -91).item()
                tests.append({'n': n, 'output_equal': True, 'tail_guard': True})
        rows.append({'case': name, 'rejected': False, 'shared_bytes': kernel.metadata.shared,
                     'ttgir_conversions': kernel.asm['ttgir'].count('ttg.convert_layout'),
                     'gpu_tests': tests})
    report = {'version': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'output_spt': args.output_spt, 'device_execution': args.check, 'cases': rows}
    if args.check: report['device'] = torch.cuda.get_device_name()
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__': main()
