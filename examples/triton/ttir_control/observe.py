"""Observe reduction regions, carried values, and conditional execution in TTIR."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = Path(__file__).resolve().parent


@triton.jit
def row_sum(x, out, AXIS: tl.constexpr):
    i = tl.arange(0, 2)[:, None]
    j = tl.arange(0, 4)[None, :]
    v = tl.load(x + i * 4 + j)
    s = tl.sum(v, AXIS)
    o = tl.arange(0, 2 if AXIS == 1 else 4)
    tl.store(out + o, s)


@triton.jit
def maximum_with_index(x, values, indices):
    i = tl.arange(0, 4)
    v = tl.load(x + i)
    value, index = tl.max(v, 0, return_indices=True)
    tl.store(values, value)
    tl.store(indices, index)


@triton.jit
def carried(out, K):
    acc = tl.full((), 10, tl.int32)
    for k in range(K):
        acc = acc + k
    tl.store(out, acc)


@triton.jit
def choose_runtime(a, b, out, flag):
    if flag:
        v = tl.load(a)
    else:
        v = tl.load(b)
    tl.store(out, v)


@triton.jit
def choose_static(a, b, out, USE_A: tl.constexpr):
    if USE_A:
        v = tl.load(a)
    else:
        v = tl.load(b)
    tl.store(out, v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE.parent / 'runs/ttir_control')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if triton.__version__ != '3.8.0':
        raise RuntimeError('Use the pinned Triton 3.8.0 environment')
    os.environ['TRITON_CACHE_DIR'] = str((args.output / '.cache').resolve())
    rows = []
    cases = [
        ('rows', row_sum, {'x': '*fp32', 'out': '*fp32', 'AXIS': 'constexpr'}, {'AXIS': 1}),
        ('columns', row_sum, {'x': '*fp32', 'out': '*fp32', 'AXIS': 'constexpr'}, {'AXIS': 0}),
        ('argmax', maximum_with_index, {'x': '*fp32', 'values': '*fp32', 'indices': '*i32'}, {}),
        ('loop', carried, {'out': '*i32', 'K': 'i32'}, {}),
        ('runtime_if', choose_runtime, {'a': '*fp32', 'b': '*fp32', 'out': '*fp32', 'flag': 'i32'}, {}),
        ('static_true', choose_static, {'a': '*fp32', 'b': '*fp32', 'out': '*fp32', 'USE_A': 'constexpr'}, {'USE_A': True}),
        ('static_false', choose_static, {'a': '*fp32', 'b': '*fp32', 'out': '*fp32', 'USE_A': 'constexpr'}, {'USE_A': False}),
    ]
    for name, fn, signature, constants in cases:
        compiled = triton.compile(ASTSource(fn, signature, constexprs=constants),
                                  target=GPUTarget('cuda', 89, 32), options={'num_warps': 4, 'num_stages': 1})
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        for stage in ['ttir', 'ttgir', 'llir', 'ptx']:
            text = compiled.asm[stage]
            if stage in ['ttir', 'ttgir']:
                from triton._C.libtriton import ir, nvidia
                ctx = ir.context(); ir.load_dialects(ctx); nvidia.load_dialects(ctx)
                tmp = folder / 'with_locations.mlir'; tmp.write_text(text)
                text = ir.parse_mlir_module(str(tmp.resolve()), ctx).str_nodebug()
                tmp.unlink()
            (folder / f'kernel.{stage}.txt').write_text(text + '\n')
        rows.append({'case': name, 'constants': constants, 'shared_bytes': compiled.metadata.shared})
    checks = []
    if args.check:
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
            raise RuntimeError('Checks require the reference sm_89 device')
        x = torch.arange(1, 9, device='cuda', dtype=torch.float32).reshape(2, 4)
        for axis in [0, 1]:
            out = torch.empty(4 if axis == 0 else 2, device='cuda')
            row_sum[(1,)](x, out, AXIS=axis)
            torch.testing.assert_close(out, x.sum(axis))
            checks.append({'case': 'sum', 'axis': axis, 'output': out.tolist()})
        for vals in [[7, 9, 9, 4], [-8, -2, -2, -7], [4, 4, 4, 4]]:
            x = torch.tensor(vals, device='cuda', dtype=torch.float32)
            v = torch.empty(1, device='cuda')
            i = torch.empty(1, device='cuda', dtype=torch.int32)
            maximum_with_index[(1,)](x, v, i)
            assert v.item() == max(vals) and i.item() == vals.index(max(vals))
            checks.append({'case': 'argmax', 'input': vals, 'output': [v.item(), i.item()]})
        out = torch.empty(1, device='cuda', dtype=torch.int32)
        for k in [0, 1, 3, 7]:
            carried[(1,)](out, k)
            assert out.item() == 10 + sum(range(k))
            checks.append({'case': 'loop', 'k': k, 'output': out.item()})
        a = torch.tensor([3.], device='cuda'); b = torch.tensor([7.], device='cuda')
        out = torch.empty(1, device='cuda')
        for flag in [0, 1]:
            choose_runtime[(1,)](a, b, out, flag)
            assert out.item() == (3 if flag else 7)
            checks.append({'case': 'runtime_if', 'flag': flag, 'output': out.item()})
            choose_static[(1,)](a, b, out, USE_A=bool(flag))
            assert out.item() == (3 if flag else 7)
            checks.append({'case': 'static_if', 'flag': flag, 'output': out.item()})
    report = {'triton': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'compiled': rows, 'device_checks': checks, 'performance_measured': False,
              'observer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Compiled {len(rows)} programs; device checks: {len(checks)}')


if __name__ == '__main__':
    main()
