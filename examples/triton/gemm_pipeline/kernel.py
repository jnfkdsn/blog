"""Tiled GEMM and the compiler checkpoints shared by three experiments."""
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from labtools import pipeline as helpers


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
