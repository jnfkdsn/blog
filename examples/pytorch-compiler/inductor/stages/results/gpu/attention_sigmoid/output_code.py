# AOT ID: ['0_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_size_stride_grouped = torch._C._dynamo.guards.assert_size_stride_grouped
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/.cache/inductor/5c/c5cv6tzfg4a7uui25uosnm37za4bailnofdd7lfbdmrie4tst4if.py
# Topologically Sorted Source Nodes: [matmul, mul, sigmoid], Original ATen: [aten.view, aten.mul, aten.sigmoid]
# Source node to ATen node mapping:
#   matmul => view_2
#   mul => mul
#   sigmoid => sigmoid
# Graph fragment:
#   %bmm : Tensor "f16[8, 32, 32][1024, 32, 1]cuda:0" = PlaceHolder[target=bmm]
#   %view_2 : Tensor "f16[2, 4, 32, 32][4096, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [2, 4, 32, 32]), kwargs = {})
#   %mul : Tensor "f16[2, 4, 32, 32][4096, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_2, 0.125), kwargs = {})
#   %sigmoid : Tensor "f16[2, 4, 32, 32][4096, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%mul,), kwargs = {})
#   return %expand_2
triton_poi_fused_mul_sigmoid_view_0 = async_compile.triton('triton_poi_fused_mul_sigmoid_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=24, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_mul_sigmoid_view_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 49152}, 'backend_hash': '1BF60CE8B02430F2377FD835145761CB03133B83A071E6D5757BC4D0808DDE95', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_sigmoid_view_0(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tl.full([1], 0.125, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tl.sigmoid(tmp2)
    tl.store(in_out_ptr0 + (x0), tmp3, None)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1 = args
        args.clear()
        assert_size_stride_grouped((arg1_1, arg0_1), ((2, 4, 32, 64), (2, 4, 32, 64)), ((8192, 2048, 64, 1), (8192, 2048, 64, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf0 = empty_strided_cuda((8, 32, 32), (1024, 32, 1), torch.float16)
            # Topologically Sorted Source Nodes: [matmul, transpose], Original ATen: [aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(arg1_1, (8, 32, 64), (2048, 64, 1), 0), reinterpret_tensor(arg0_1, (8, 64, 32), (2048, 1, 64), 0), out=buf0)
            del arg0_1
            del arg1_1
            buf1 = reinterpret_tensor(buf0, (2, 4, 32, 32), (4096, 1024, 32, 1), 0); del buf0  # reuse
            # Topologically Sorted Source Nodes: [matmul, mul, sigmoid], Original ATen: [aten.view, aten.mul, aten.sigmoid]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_sigmoid_view_0.run(buf1, 8192, stream=raw_stream0)
            assert_size_stride(arg2_1, (2, 4, 32, 64), (8192, 2048, 64, 1), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            buf2 = empty_strided_cuda((8, 32, 64), (2048, 64, 1), torch.float16)
            # Topologically Sorted Source Nodes: [matmul, mul, sigmoid, matmul_1], Original ATen: [aten.view, aten.mul, aten.sigmoid, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf1, (8, 32, 32), (1024, 32, 1), 0), reinterpret_tensor(arg2_1, (8, 32, 64), (2048, 64, 1), 0), out=buf2)
            del arg2_1
            del buf1
        return (reinterpret_tensor(buf2, (2, 4, 32, 64), (8192, 2048, 64, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2, 4, 32, 64), (8192, 2048, 64, 1), device='cuda:0', dtype=torch.float16)
    arg1_1 = rand_strided((2, 4, 32, 64), (8192, 2048, 64, 1), device='cuda:0', dtype=torch.float16)
    arg2_1 = rand_strided((2, 4, 32, 64), (8192, 2048, 64, 1), device='cuda:0', dtype=torch.float16)
    return [arg0_1, arg1_1, arg2_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
