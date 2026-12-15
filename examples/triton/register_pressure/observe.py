"""Compile the same tiled GEMM with controlled register limits on sm_89."""
import argparse
import ctypes
import json
import os
import re
import subprocess
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = Path(__file__).resolve().parent


@triton.jit
def tiles(a, b, c, tiles_count, BM: tl.constexpr, BN: tl.constexpr):
    i = tl.arange(0, BM)
    j = tl.arange(0, BN)
    r = tl.arange(0, 32)
    acc = tl.full((BM, BN), 0, tl.float32)
    for t in range(tiles_count):
        k = t * 32 + r
        av = tl.load(a + i[:, None] * 256 + k[None, :])
        bv = tl.load(b + k[:, None] * BN + j[None, :])
        acc = tl.dot(av, bv, acc)
    tl.store(c + i[:, None] * BN + j[None, :], acc)


def resources(kernel):
    """Ask the driver about the loaded cubin, using its actual shared allocation."""
    kernel._init_handles()
    cuda = ctypes.CDLL('libcuda.so.1')
    occ = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor
    occ.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_size_t]
    blocks = ctypes.c_int()
    status = occ(ctypes.byref(blocks), ctypes.c_void_p(kernel.function),
                 kernel.metadata.num_warps * 32, kernel.metadata.shared)
    if status:
        raise RuntimeError(f'cuOccupancyMaxActiveBlocksPerMultiprocessor: {status}')
    props = {}
    for name, attr in [('max_threads_per_sm', 39), ('registers_per_sm', 82),
                       ('shared_bytes_per_sm', 81), ('warp_size', 10)]:
        value = ctypes.c_int()
        if cuda.cuDeviceGetAttribute(ctypes.byref(value), attr, 0):
            raise RuntimeError(f'cuDeviceGetAttribute: {attr}')
        props[name] = value.value
    return {'registers_per_thread': kernel.n_regs,
            'local_bytes_per_thread': kernel.n_spills * 4,
            'triton_n_spills': kernel.n_spills,
            'shared_bytes_per_cta': kernel.metadata.shared,
            'max_active_ctas_per_sm': blocks.value,
            'max_active_warps_per_sm': blocks.value * kernel.metadata.num_warps,
            'device_limits': props}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results/register_pressure')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--bm', type=int, choices=[32, 64, 128], default=64)
    ap.add_argument('--bn', type=int, choices=[32, 64, 128], default=128)
    ap.add_argument('--warps', type=int, choices=[4, 8], default=4)
    ap.add_argument('--limits', type=int, nargs='+', default=[0, 64, 32])
    args = ap.parse_args()
    assert triton.__version__ == '3.8.0'
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR', str(HERE.parent / '.cache/register_pressure'))
    bin_dir = Path(triton.__file__).parent / 'backends/nvidia/bin'
    version = subprocess.run([str(bin_dir / 'ptxas'), '--version'],
                             check=True, capture_output=True, text=True).stdout
    report = {'triton': triton.__version__, 'commit': 'c01b6774b1865984607d89d89d3a10833de92037',
              'target': 'sm_89', 'BM': args.bm, 'BN': args.bn, 'BK': 32,
              'num_warps': args.warps, 'num_stages': 3,
              'ptxas_version': version, 'gpu': args.check, 'cases': {}}
    if args.check:
        import torch
        report['device'] = torch.cuda.get_device_name()
    for limit in args.limits:
        name = f'maxnreg{limit}' if limit else 'default'
        dest = args.out / name
        dest.mkdir(exist_ok=True)
        options = {'num_warps': args.warps, 'num_stages': 3}
        if limit:
            options['maxnreg'] = limit
        kernel = triton.compile(ASTSource(tiles,
            {'a': '*fp16', 'b': '*fp16', 'c': '*fp32', 'tiles_count': 'i32',
             'BM': 'constexpr', 'BN': 'constexpr'},
            constexprs={'BM': args.bm, 'BN': args.bn},
            attrs={(i,): [('tt.divisibility', 16)] for i in range(3)}),
            target=GPUTarget('cuda', 89, 32), options=options)
        for ext in ['ttir', 'ttgir', 'llir', 'ptx']:
            (dest / f'kernel.{ext}').write_text(kernel.asm[ext])
        # Keep binary output in the ignored runs directory; publish only its disassembly.
        scratch = HERE / 'runs' / f'{args.bm}x{args.bn}w{args.warps}' / name
        scratch.mkdir(parents=True, exist_ok=True)
        binary = scratch / 'kernel.cubin'
        binary.write_bytes(kernel.asm['cubin'])
        sass = subprocess.run([str(bin_dir / 'cuobjdump'), '--dump-sass', str(binary)],
                              check=True, capture_output=True, text=True).stdout
        (dest / 'kernel.sass.txt').write_text(sass)
        resource = subprocess.run([str(bin_dir / 'cuobjdump'), '--dump-resource-usage', str(binary)],
                                  check=True, capture_output=True, text=True).stdout
        (dest / 'resources.txt').write_text(resource)
        row = {'maxnreg': limit or None, 'tests': [],
               'sass_local_loads': len(re.findall(r'\bLDL\b', sass)),
               'sass_local_stores': len(re.findall(r'\bSTL\b', sass)),
               'ptx_local_loads': len(re.findall(r'\bld.local\b', kernel.asm['ptx'])),
               'ptx_local_stores': len(re.findall(r'\bst.local\b', kernel.asm['ptx']))}
        if args.check:
            for k in [0, 1, 31, 32, 33, 64, 65, 128, 255, 256]:
                for seed in [11, 31]:
                    torch.manual_seed(seed)
                    a = torch.randint(-2, 3, (args.bm, 256), device='cuda').half()
                    b = torch.randint(-2, 3, (256, args.bn), device='cuda').half()
                    a[:, k:] = 0
                    b[k:, :] = 0
                    out = torch.full((args.bm * args.bn + 16,), -777., device='cuda')
                    kernel[(1, 1, 1)](a, b, out, triton.cdiv(k, 32))
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out[:args.bm * args.bn].reshape(args.bm, args.bn).double(),
                                               a[:, :k].double() @ b[:k, :].double(), atol=0, rtol=0)
                    assert bool((out[args.bm * args.bn:] == -777).all())
                    row['tests'].append({'K': k, 'seed': seed, 'exact': True, 'guard_ok': True})
            row.update(resources(kernel))
        report['cases'][name] = row
        print(name, {key: value for key, value in row.items() if key != 'tests'}, flush=True)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
