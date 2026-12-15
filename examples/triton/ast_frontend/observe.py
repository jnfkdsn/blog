"""Save Python AST, unoptimized frontend IR, and optimized TTIR."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.compiler import ASTSource

HERE = Path(__file__).resolve().parent


@triton.jit
def increment(x, y, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    p = x + offsets
    v = tl.load(p, offsets < n, other=0)
    result = v + 1
    tl.store(y + offsets, result, offsets < n)


@triton.jit
def invalid_pointer(x, out):
    p = x + 0.5
    tl.store(out, tl.load(p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE.parent / 'runs/ast_frontend')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if triton.__version__ != '3.8.0': raise RuntimeError('Use Triton 3.8.0')
    target = GPUTarget('cuda', 89, 32); backend = CUDABackend(target)
    options = backend.parse_options({'num_warps': 4, 'num_stages': 1})
    cases = [
        ('float', increment, {'x': '*fp32', 'y': '*fp32', 'n': 'i32', 'BLOCK': 'constexpr'}, {'BLOCK': 8}),
        ('integer', increment, {'x': '*i32', 'y': '*i32', 'n': 'i32', 'BLOCK': 'constexpr'}, {'BLOCK': 8}),
        ('constant_n', increment, {'x': '*fp32', 'y': '*fp32', 'n': 'constexpr', 'BLOCK': 'constexpr'}, {'BLOCK': 8, 'n': 3}),
        ('bad_pointer', invalid_pointer, {'x': '*fp32', 'out': '*fp32'}, {}),
    ]
    records = []
    for name, fn, signature, constants in cases:
        folder = args.output / name; folder.mkdir(exist_ok=True)
        (folder / 'ast.txt').write_text(ast.dump(fn.parse(), indent=2) + '\n')
        source = ASTSource(fn, signature, constexprs=constants)
        ctx = ir.context(); ir.load_dialects(ctx); backend.load_dialects(ctx)
        try:
            module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
        except Exception as exc:
            if name != 'bad_pointer': raise
            messages = []; cause = exc
            while cause is not None:
                messages.append(str(cause)); cause = cause.__cause__
            (folder / 'error.txt').write_text('\n'.join(messages) + '\n')
            records.append({'case': name, 'rejected': True, 'diagnostic': messages[-1]})
            continue
        if name == 'bad_pointer': raise AssertionError('Pointer + float must be rejected')
        (folder / 'frontend.mlir').write_text(module.str_nodebug() + '\n')
        backend.make_ttir(module, {}, options, 89)
        (folder / 'optimized.mlir').write_text(module.str_nodebug() + '\n')
        records.append({'case': name, 'signature': signature, 'constants': constants, 'rejected': False})
    report = {'version': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'cases': records, 'device_execution': False,
              'observer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Valid frontend modules:', sum(not row['rejected'] for row in records), '; expected rejection: 1')


if __name__ == '__main__':
    main()
