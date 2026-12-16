"""Complete tiled GEMM: native compiler checkpoints, output checks and repeated timing."""
import argparse
import importlib.util
import json
import os
import re
import statistics
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pipeline_helpers', HERE.parent / 'software_pipeline/observe.py')
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
spec2 = importlib.util.spec_from_file_location('register_helpers', HERE.parent / 'register_pressure/observe.py')
regs = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(regs)


@triton.jit
def matmul(a, b, bias, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, EPILOGUE: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.arange(0, 32)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, 32):
        k = start + r
        av = tl.load(a + m[:, None] * K + k[None, :],
                     (m[:, None] < M) & (k[None, :] < K), other=0)
        bv = tl.load(b + k[:, None] * N + n[None, :],
                     (k[:, None] < K) & (n[None, :] < N), other=0)
        acc = tl.dot(av, bv, acc)
    if EPILOGUE:
        bias_value = tl.load(bias + n, n < N, other=0)
        acc = tl.maximum(acc + bias_value[None, :], 0)
    tl.store(c + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


CONFIGS = {
    'tile32x64_s1': (32, 64, 1, 0, False),
    'tile32x64_s3': (32, 64, 3, 0, False),
    'tile64x128_s3': (64, 128, 3, 0, False),
    'tile64x128_cap64': (64, 128, 3, 64, False),
    'tile32x64_epilogue': (32, 64, 3, 0, True),
}


def compile_kernel(shape, config):
    bm, bn, stages, limit, epilogue = config
    signature = {'a': '*fp16', 'b': '*fp16', 'bias': '*fp32', 'c': '*fp32',
                 **{k: 'constexpr' for k in ['M', 'N', 'K', 'BM', 'BN', 'EPILOGUE']}}
    values = dict(zip(['M', 'N', 'K'], shape))
    values.update(BM=bm, BN=bn, EPILOGUE=epilogue)
    options = {'num_warps': 4, 'num_stages': stages}
    if limit:
        options['maxnreg'] = limit
    return triton.compile(ASTSource(matmul, signature, constexprs=values,
        attrs={(i,): [('tt.divisibility', 16)] for i in range(4)}),
        target=GPUTarget('cuda', 89, 32), options=options)


def snapshot(kernel, dest, opt=None, stages=3):
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ['ttir', 'ttgir', 'llir', 'ptx']:
        (dest / f'kernel.{ext}').write_text(kernel.asm[ext])
    helpers.clean(dest / 'kernel.ttir', dest / 'ttir.mlir')
    helpers.clean(dest / 'kernel.ttgir', dest / 'ttgir.mlir')
    if opt:
        checkpoints = [
            ('initial', ['--convert-triton-to-tritongpu=target=cuda:89 num-warps=4']),
            ('coalesced', ['--tritongpu-coalesce', '--tritongpu-F32DotTC=emu-tf32=true',
                           '--triton-nvidia-gpu-plan-cta', '--tritongpu-remove-layout-conversions',
                           '--tritongpu-optimize-thread-locality']),
            ('mma', ['--tritongpu-accelerate-matmul']),
            ('prepared', ['--tritongpu-remove-layout-conversions', '--tritongpu-optimize-dot-operands',
                          '--triton-loop-aware-cse', '--tritongpu-fuse-nested-loops', '--canonicalize',
                          '--triton-licm', '--canonicalize', '--tritongpu-combine-tensor-select-and-if']),
            ('scheduled', [f'--tritongpu-assign-latencies=num-stages={stages}', '--tritongpu-schedule-loops']),
            ('expanded', [f'--tritongpu-pipeline=num-stages={stages}', '--canonicalize', '--cse'])]
        source = dest / 'ttir.mlir'
        for name, flags in checkpoints:
            helpers.native(opt, source, dest / f'{name}.mlir', flags)
            source = dest / f'{name}.mlir'
        helpers.native(opt, source, dest / 'prefetched.mlir',
                       ['--triton-loop-aware-cse', '--tritongpu-prefetch', '--canonicalize', '--cse'])
        helpers.native(opt, dest / 'ttgir.mlir', dest / 'allocated.mlir',
                       ['--allocate-shared-memory-nv=compute-capability=89 ptx-version=88'])
        helpers.native(opt, dest / 'allocated.mlir', dest / 'lowered.mlir',
                       ['--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88', '--reconcile-unrealized-casts'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--triton-opt', type=Path, help='optional native pass snapshots')
    ap.add_argument('--out', type=Path, default=HERE.parent / 'runs/gemm-pipeline')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--configs', nargs='+', choices=list(CONFIGS), default=list(CONFIGS))
    args = ap.parse_args()
    if args.bench and not args.check:
        ap.error('--bench requires --check')
    if triton.__version__ != '3.8.0':
        ap.error('requires Triton 3.8.0')
    if args.triton_opt and not args.triton_opt.is_file():
        ap.error('pass the path to triton-opt, or omit it for the normal backend output')
    if args.out.resolve().is_relative_to((HERE.parent / 'results').resolve()):
        ap.error('choose a new output directory outside results/')
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR', str(HERE.parent / '.cache/gemm_pipeline'))
    report = {'triton': triton.__version__, 'reference_commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'gpu': args.check, 'cases': {}, 'bench': None}
    if args.check:
        import torch
        report['device'] = torch.cuda.get_device_name()
    for name in args.configs:
        cfg = CONFIGS[name]
        kernel = compile_kernel((64, 128, 128), cfg)
        snapshot(kernel, args.out / name, args.triton_opt, cfg[2])
        row = {'config': cfg, 'compile_shape': [64, 128, 128], 'shared': kernel.metadata.shared,
               'mma_static': len(re.findall(r'mma.sync', kernel.asm['ptx'])),
               'cp_async_static': len(re.findall(r'cp.async.c[ag]', kernel.asm['ptx'])), 'tests': []}
        if args.check:
            for shape in [(64, 128, 0), (16, 16, 1), (32, 64, 32), (33, 65, 33),
                          (64, 128, 128), (129, 257, 65)]:
                m, n, k = shape
                tested = compile_kernel(shape, cfg)
                for seed in [11, 31]:
                    torch.manual_seed(seed)
                    a = torch.randint(-2, 3, (m, k), device='cuda').half()
                    b = torch.randint(-2, 3, (k, n), device='cuda').half()
                    bias = torch.randint(-3, 4, (n,), device='cuda').float()
                    out = torch.full((m*n+16,), -777., device='cuda')
                    tested[(triton.cdiv(m, cfg[0]), triton.cdiv(n, cfg[1]), 1)](a, b, bias, out)
                    torch.cuda.synchronize()
                    ref = a.double() @ b.double()
                    if cfg[4]:
                        ref = (ref + bias.double()).clamp_min(0)
                    torch.testing.assert_close(out[:m*n].reshape(m,n).double(), ref, atol=0, rtol=0)
                    assert bool((out[m*n:] == -777).all())
                    row['tests'].append({'shape': shape, 'seed': seed, 'exact': True, 'guard_ok': True})
                if shape == (33, 65, 33) and name == 'tile32x64_s3':
                    snapshot(tested, args.out / 'tail', args.triton_opt, cfg[2])
            row.update(regs.resources(kernel))
        report['cases'][name] = row
        print(name, row['shared'], row['mma_static'], row['cp_async_static'], len(row['tests']), flush=True)
    if args.bench:
        from triton.testing import do_bench_cudagraph
        shape = (1024, 1024, 512)
        m, n, k = shape
        torch.manual_seed(37)
        a = torch.randint(-2, 3, (m, k), device='cuda').half()
        b = torch.randint(-2, 3, (k, n), device='cuda').half()
        bias = torch.zeros((n,), device='cuda')
        ref = a.double() @ b.double()
        funcs = {}; measurements = {}; kernels = {}
        for name in args.configs:
            if CONFIGS[name][4]:
                continue  # Separate workload; timing comparison uses plain GEMM only.
            cfg = CONFIGS[name]
            ker = compile_kernel(shape, cfg)
            out = torch.empty((m, n), device='cuda')
            grid = (triton.cdiv(m, cfg[0]), triton.cdiv(n, cfg[1]), 1)
            def launch(ker=ker, out=out, grid=grid):
                ker[grid](a, b, bias, out)
            launch(); torch.cuda.synchronize()
            torch.testing.assert_close(out.double(), ref, atol=0, rtol=0)
            funcs[name] = launch
            kernels[name] = ker
            snapshot(ker, args.out / 'bench' / name)
            measurements[name] = {'samples_ms': [], 'grid': grid, **regs.resources(ker), 'exact': True}
        names = list(funcs)
        # All kernels have compiled and passed checks before warmup and interleaved measurement.
        for fn in funcs.values():
            do_bench_cudagraph(fn, rep=40)
        for round_id in range(6):
            order = names if round_id % 2 == 0 else list(reversed(names))
            for name in order:
                ms = do_bench_cudagraph(funcs[name], rep=40)
                measurements[name]['samples_ms'].append(ms)
        for row in measurements.values():
            row['median_ms'] = statistics.median(row['samples_ms'])
            row['tflops'] = 2*m*n*k / (row['median_ms']*1e9)
        report['bench'] = {'shape': shape, 'method': 'do_bench_cudagraph, rep=40 ms, six alternating-order rounds',
                           'timed_region': 'device kernel sequence with reused inputs, no compile/allocation',
                           'cases': measurements}
        print(json.dumps(report['bench'], indent=2), flush=True)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
