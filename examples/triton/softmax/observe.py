"""Row Softmax: one fused kernel versus max / exp+sum / normalize kernels."""
import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton._C.libtriton import ir, nvidia

HERE = Path(__file__).resolve().parent

@triton.jit
def softmax_stage(x, out, lengths, maxima, sums, exponentials,
                  N: tl.constexpr, B: tl.constexpr, STAGE: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    length = tl.load(lengths + row)
    if STAGE == 0 or STAGE == 1:
        v = tl.load(x + row * N + j, j < length, other=-float('inf'))
        maximum = tl.max(v, 0)
        maximum = tl.where(length > 0, maximum, 0.0)
    if STAGE == 0:
        e = tl.exp(v - maximum)
        total = tl.sum(e, 0)
        denominator = tl.where(length > 0, total, 1.0)
        tl.store(out + row * N + j, e / denominator, j < N)
    elif STAGE == 1:
        tl.store(maxima + row, maximum)
    elif STAGE == 2:
        v = tl.load(x + row * N + j, j < length, other=-float('inf'))
        maximum = tl.load(maxima + row)
        e = tl.exp(v - maximum)
        total = tl.sum(e, 0)
        denominator = tl.where(length > 0, total, 1.0)
        tl.store(exponentials + row * N + j, e, j < N)
        tl.store(sums + row, denominator)
    else:
        e = tl.load(exponentials + row * N + j, j < N, other=0.0)
        denominator = tl.load(sums + row)
        tl.store(out + row * N + j, e / denominator, j < N)


def compile_stage(n, warps, stage):
    signature = {k: '*fp32' for k in ['x', 'out', 'maxima', 'sums', 'exponentials']}
    signature['lengths'] = '*i32'
    signature.update({k: 'constexpr' for k in ['N', 'B', 'STAGE']})
    return triton.compile(ASTSource(softmax_stage, signature, constexprs={
        'N': n, 'B': triton.next_power_of_2(n), 'STAGE': stage}),
        target=GPUTarget('cuda', 89, 32), options={'num_warps': warps, 'enable_fp_fusion': False})


def save_kernel(kernel, dest, opt):
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ['ttir', 'ttgir', 'llir', 'ptx']:
        (dest / f'kernel.{ext}').write_text(kernel.asm[ext])
    ctx = ir.context(); ir.load_dialects(ctx); nvidia.load_dialects(ctx)
    module = ir.parse_mlir_module(str((dest / 'kernel.ttgir').resolve()), ctx); module.context = ctx
    (dest / 'input.mlir').write_text(module.str_nodebug())
    if opt:
        allocated = subprocess.run([str(opt.resolve()), str(dest / 'input.mlir'),
            '--allocate-shared-memory-nv=compute-capability=89 ptx-version=88', '--verify-each'],
            text=True, capture_output=True, check=True)
        (dest / 'allocated.mlir').write_text(allocated.stdout)
        cmd = [str(opt.resolve()), str(dest / 'input.mlir'),
               '--allocate-shared-memory-nv=compute-capability=89 ptx-version=88',
               '--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88',
               '--reconcile-unrealized-casts', '--verify-each']
        result = subprocess.run(cmd, text=True, capture_output=True, check=True)
        (dest / 'lowered.mlir').write_text(result.stdout)
        (dest / 'lowering.log.txt').write_text(result.stderr)
    ptx = kernel.asm['ptx']
    return {'shared_bytes': kernel.metadata.shared,
            'shuffle_instructions': len(re.findall(r'\bshfl.sync', ptx)),
            'barriers': ptx.count('bar.sync'),
            'global_loads': re.findall(r'\bld.global[.\w]*', ptx),
            'global_stores': re.findall(r'\bst.global[.\w]*', ptx),
            'exp2_instructions': ptx.count('ex2.approx'),
            'registers': None, 'spills': None}


def launch(kernels, buffers, rows, split):
    if split:
        for stage in [1, 2, 3]:
            kernels[stage][(rows, 1, 1)](*buffers)
    else:
        kernels[0][(rows, 1, 1)](*buffers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/softmax')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--triton-opt', type=Path)
    ap.add_argument('--cols', type=int, default=1000)
    ap.add_argument('--rows', type=int, default=512)
    ap.add_argument('--warps', type=int, nargs='+', default=[1, 4])
    args = ap.parse_args()
    assert args.cols > 0 and args.rows > 0 and all(w in [1, 2, 4, 8] for w in args.warps)
    assert triton.__version__ == '3.8.0'
    os.environ.setdefault('TRITON_CACHE_DIR', str(HERE.parent / '.cache/softmax'))
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'triton': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'shape': [args.rows, args.cols],
              'gpu': args.check or args.bench, 'kernels': {}, 'tests': [], 'benchmark': None}
    compiled = {}
    for warps in args.warps:
        compiled[warps] = [compile_stage(args.cols, warps, stage) for stage in range(4)]
        for stage, kernel in enumerate(compiled[warps]):
            name = f'warps{warps}_stage{stage}'
            report['kernels'][name] = save_kernel(kernel, args.out / name, args.triton_opt)
    if args.check or args.bench:
        import torch
        report['device'] = torch.cuda.get_device_name()
        def buffers(x, lengths):
            rows, cols = x.shape
            y = torch.full((rows * cols + 16,), -777.0, device='cuda')
            m = torch.empty((rows,), device='cuda'); s = torch.empty_like(m)
            e = torch.empty_like(x)
            return [x, y, lengths, m, s, e]
        if args.check:
            for n in sorted(set([1, 17, 128, 257, args.cols])):
                lengths = torch.tensor([0, n, n // 2, n - 1], device='cuda', dtype=torch.int32)
                for kind in ['random', 'offset1000', 'constant']:
                    torch.manual_seed(17)
                    x = torch.randn((4, n), device='cuda', dtype=torch.float32)
                    if kind == 'offset1000': x += 1000
                    if kind == 'constant': x.fill_(7)
                    ref = torch.zeros_like(x, dtype=torch.float64)
                    for row, length in enumerate(lengths.tolist()):
                        if length: ref[row, :length] = torch.softmax(x[row, :length].double(), 0)
                    for warps in args.warps:
                        ks = compiled[warps] if n == args.cols else [compile_stage(n, warps, stage) for stage in range(4)]
                        for split in [False, True]:
                            bs = buffers(x, lengths)
                            launch(ks, bs, 4, split); torch.cuda.synchronize()
                            y = bs[1][:4*n].reshape(4, n)
                            torch.testing.assert_close(y.double(), ref, atol=2e-7, rtol=3e-6)
                            assert bool((bs[1][4*n:] == -777).all())
                            assert bool((y[torch.arange(n, device='cuda')[None,:] >= lengths[:,None]] == 0).all())
                            report['tests'].append({'cols': n, 'input': kind, 'warps': warps, 'split': split,
                                'max_absolute_error': float((y.double() - ref).abs().max()),
                                'row_sums': y.sum(1).tolist(), 'guard_ok': True})
        if args.bench:
            torch.manual_seed(21)
            x = torch.randn((args.rows, args.cols), device='cuda')
            lengths = torch.full((args.rows,), args.cols, device='cuda', dtype=torch.int32)
            bs = buffers(x, lengths)
            funcs = {f'fused_w{w}': (lambda w=w: launch(compiled[w], bs, args.rows, False)) for w in args.warps}
            funcs.update({f'split_w{w}': (lambda w=w: launch(compiled[w], bs, args.rows, True)) for w in args.warps})
            for f in funcs.values():
                for _ in range(10): f()
            torch.cuda.synchronize()
            rounds = []
            names = list(funcs)
            for iteration in range(6):
                order = names if iteration % 2 == 0 else names[::-1]
                rounds.append({name: triton.testing.do_bench(funcs[name], warmup=25, rep=60, return_mode='median') for name in order})
            report['benchmark'] = {'shape': [args.rows, args.cols], 'all_rows_full': True,
                'method': 'CUDA events through triton.testing.do_bench; cache flushed by helper; six reversed-order rounds',
                'rounds_ms': rounds, 'median_ms': {n: statistics.median(r[n] for r in rounds) for n in names},
                'logical_fp32_bytes': {'fused': 4 * 2 * args.rows * args.cols,
                                      'split': 4 * (5 * args.rows * args.cols + 4 * args.rows)},
                'logical_lengths_bytes': {'fused': 4 * args.rows, 'split': 8 * args.rows}}
        for warps, ks in compiled.items():
            for stage, k in enumerate(ks):
                k._init_handles()
                report['kernels'][f'warps{warps}_stage{stage}'].update(registers=k.n_regs, spills=k.n_spills)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Correctness cases:', len(report['tests']))
    print('Kernels:', {n: {k: v for k, v in d.items() if k in ['shared_bytes', 'barriers', 'registers', 'spills']} for n, d in report['kernels'].items()})
    if report['benchmark']: print('Median ms:', report['benchmark']['median_ms'])

if __name__ == '__main__': main()
