# AOT ID: ['12_inference']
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


# kernel path: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/inductor-opt/cache/ya/cyazjqx7lznrtcnp7anhwswpfzv7kj7yyymysmwdxfsidncwt7wg.py
# Topologically Sorted Source Nodes: [mul, add, a, mul_1, add_1, a_1, mul_2, add_2, a_2, mul_3, add_3, a_3, mul_4, add_4, a_4, getitem, getitem_1, add_5, getitem_2, add_6, getitem_3, add_7, getitem_4, add_8, getitem_5, add_9, getitem_6, add_10, getitem_7, add_11, getitem_8, add_12, mul_5], Original ATen: [aten.mul, aten.add, aten.tanh, aten.slice]
# Source node to ATen node mapping:
#   a => tanh
#   a_1 => tanh_1
#   a_2 => tanh_2
#   a_3 => tanh_3
#   a_4 => tanh_4
#   add => add
#   add_1 => add_1
#   add_10 => add_10
#   add_11 => add_11
#   add_12 => add_12
#   add_2 => add_2
#   add_3 => add_3
#   add_4 => add_4
#   add_5 => add_5
#   add_6 => add_6
#   add_7 => add_7
#   add_8 => add_8
#   add_9 => add_9
#   getitem => slice_1, slice_2
#   getitem_1 => slice_3, slice_4
#   getitem_2 => slice_5, slice_6
#   getitem_3 => slice_7, slice_8
#   getitem_4 => slice_10, slice_9
#   getitem_5 => slice_11, slice_12
#   getitem_6 => slice_13, slice_14
#   getitem_7 => slice_15, slice_16
#   getitem_8 => slice_17, slice_18
#   mul => mul
#   mul_1 => mul_1
#   mul_2 => mul_2
#   mul_3 => mul_3
#   mul_4 => mul_4
#   mul_5 => mul_5
# Graph fragment:
#   %arg0_1 : Tensor "f32[4096, 4096][4096, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %add_5 : Tensor "f32[4094, 4094][4096, 1]cuda:0" = PlaceHolder[target=add_5]
#   %add_7 : Tensor "f32[4094, 4094][4096, 1]cuda:0" = PlaceHolder[target=add_7]
#   %add_9 : Tensor "f32[4094, 4094][4096, 1]cuda:0" = PlaceHolder[target=add_9]
#   %add_11 : Tensor "f32[4094, 4094][4096, 1]cuda:0" = PlaceHolder[target=add_11]
#   %mul : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, 1.1), kwargs = {})
#   %add : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul, 0.05), kwargs = {})
#   %tanh : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%add,), kwargs = {})
#   %mul_1 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tanh, 1.1), kwargs = {})
#   %add_1 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, 0.05), kwargs = {})
#   %tanh_1 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%add_1,), kwargs = {})
#   %mul_2 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tanh_1, 1.1), kwargs = {})
#   %add_2 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, 0.05), kwargs = {})
#   %tanh_2 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%add_2,), kwargs = {})
#   %mul_3 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tanh_2, 1.1), kwargs = {})
#   %add_3 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, 0.05), kwargs = {})
#   %tanh_3 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%add_3,), kwargs = {})
#   %mul_4 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%tanh_3, 1.1), kwargs = {})
#   %add_4 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, 0.05), kwargs = {})
#   %tanh_4 : Tensor "f32[4096, 4096][4096, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.tanh.default](args = (%add_4,), kwargs = {})
#   %slice_1 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 0, -2), kwargs = {})
#   %slice_2 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_1, 1, 0, -2), kwargs = {})
#   %slice_3 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 0, -2), kwargs = {})
#   %slice_4 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 1, 1, -1), kwargs = {})
#   %add_5 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_2, %slice_4), kwargs = {})
#   %slice_5 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 0, -2), kwargs = {})
#   %slice_6 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_5, 1, 2, 9223372036854775807), kwargs = {})
#   %add_6 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %slice_6), kwargs = {})
#   %slice_7 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 1, -1), kwargs = {})
#   %slice_8 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_7, 1, 0, -2), kwargs = {})
#   %add_7 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %slice_8), kwargs = {})
#   %slice_9 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 1, -1), kwargs = {})
#   %slice_10 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_9, 1, 1, -1), kwargs = {})
#   %add_8 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %slice_10), kwargs = {})
#   %slice_11 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 1, -1), kwargs = {})
#   %slice_12 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_11, 1, 2, 9223372036854775807), kwargs = {})
#   %add_9 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_8, %slice_12), kwargs = {})
#   %slice_13 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 2, 9223372036854775807), kwargs = {})
#   %slice_14 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_13, 1, 0, -2), kwargs = {})
#   %add_10 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %slice_14), kwargs = {})
#   %slice_15 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 2, 9223372036854775807), kwargs = {})
#   %slice_16 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_15, 1, 1, -1), kwargs = {})
#   %add_11 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %slice_16), kwargs = {})
#   %slice_17 : Tensor "f32[4094, 4096][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tanh_4, 0, 2, 9223372036854775807), kwargs = {})
#   %slice_18 : Tensor "f32[4094, 4094][4096, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_17, 1, 2, 9223372036854775807), kwargs = {})
#   %add_12 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_11, %slice_18), kwargs = {})
#   %mul_5 : Tensor "f32[4094, 4094][4094, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_12, 0.1111111111111111), kwargs = {})
#   return %add_5,%add_7,%add_9,%add_11,%mul_5
triton_poi_fused_add_mul_slice_tanh_0 = async_compile.triton('triton_poi_fused_add_mul_slice_tanh_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16777216}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=24, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_slice_tanh_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 737476784}, 'backend_hash': '1BF60CE8B02430F2377FD835145761CB03133B83A071E6D5757BC4D0808DDE95', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_slice_tanh_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16760836
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 4094)
    x1 = xindex // 4094
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 4096*x1), xmask)
    tmp18 = tl.load(in_ptr0 + (1 + x0 + 4096*x1), xmask)
    tmp35 = tl.load(in_ptr0 + (2 + x0 + 4096*x1), xmask)
    tmp52 = tl.load(in_ptr0 + (4096 + x0 + 4096*x1), xmask)
    tmp69 = tl.load(in_ptr0 + (4097 + x0 + 4096*x1), xmask)
    tmp86 = tl.load(in_ptr0 + (4098 + x0 + 4096*x1), xmask)
    tmp103 = tl.load(in_ptr0 + (8192 + x0 + 4096*x1), xmask)
    tmp120 = tl.load(in_ptr0 + (8193 + x0 + 4096*x1), xmask)
    tmp137 = tl.load(in_ptr0 + (8194 + x0 + 4096*x1), xmask)
    tmp1 = tl.full([1], 1.1, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tl.full([1], 0.05, tl.float32)
    tmp4 = tmp2 + tmp3
    tmp5 = libdevice.tanh(tmp4)
    tmp6 = tmp5 * tmp1
    tmp7 = tmp6 + tmp3
    tmp8 = libdevice.tanh(tmp7)
    tmp9 = tmp8 * tmp1
    tmp10 = tmp9 + tmp3
    tmp11 = libdevice.tanh(tmp10)
    tmp12 = tmp11 * tmp1
    tmp13 = tmp12 + tmp3
    tmp14 = libdevice.tanh(tmp13)
    tmp15 = tmp14 * tmp1
    tmp16 = tmp15 + tmp3
    tmp17 = libdevice.tanh(tmp16)
    tmp19 = tmp18 * tmp1
    tmp20 = tmp19 + tmp3
    tmp21 = libdevice.tanh(tmp20)
    tmp22 = tmp21 * tmp1
    tmp23 = tmp22 + tmp3
    tmp24 = libdevice.tanh(tmp23)
    tmp25 = tmp24 * tmp1
    tmp26 = tmp25 + tmp3
    tmp27 = libdevice.tanh(tmp26)
    tmp28 = tmp27 * tmp1
    tmp29 = tmp28 + tmp3
    tmp30 = libdevice.tanh(tmp29)
    tmp31 = tmp30 * tmp1
    tmp32 = tmp31 + tmp3
    tmp33 = libdevice.tanh(tmp32)
    tmp34 = tmp17 + tmp33
    tmp36 = tmp35 * tmp1
    tmp37 = tmp36 + tmp3
    tmp38 = libdevice.tanh(tmp37)
    tmp39 = tmp38 * tmp1
    tmp40 = tmp39 + tmp3
    tmp41 = libdevice.tanh(tmp40)
    tmp42 = tmp41 * tmp1
    tmp43 = tmp42 + tmp3
    tmp44 = libdevice.tanh(tmp43)
    tmp45 = tmp44 * tmp1
    tmp46 = tmp45 + tmp3
    tmp47 = libdevice.tanh(tmp46)
    tmp48 = tmp47 * tmp1
    tmp49 = tmp48 + tmp3
    tmp50 = libdevice.tanh(tmp49)
    tmp51 = tmp34 + tmp50
    tmp53 = tmp52 * tmp1
    tmp54 = tmp53 + tmp3
    tmp55 = libdevice.tanh(tmp54)
    tmp56 = tmp55 * tmp1
    tmp57 = tmp56 + tmp3
    tmp58 = libdevice.tanh(tmp57)
    tmp59 = tmp58 * tmp1
    tmp60 = tmp59 + tmp3
    tmp61 = libdevice.tanh(tmp60)
    tmp62 = tmp61 * tmp1
    tmp63 = tmp62 + tmp3
    tmp64 = libdevice.tanh(tmp63)
    tmp65 = tmp64 * tmp1
    tmp66 = tmp65 + tmp3
    tmp67 = libdevice.tanh(tmp66)
    tmp68 = tmp51 + tmp67
    tmp70 = tmp69 * tmp1
    tmp71 = tmp70 + tmp3
    tmp72 = libdevice.tanh(tmp71)
    tmp73 = tmp72 * tmp1
    tmp74 = tmp73 + tmp3
    tmp75 = libdevice.tanh(tmp74)
    tmp76 = tmp75 * tmp1
    tmp77 = tmp76 + tmp3
    tmp78 = libdevice.tanh(tmp77)
    tmp79 = tmp78 * tmp1
    tmp80 = tmp79 + tmp3
    tmp81 = libdevice.tanh(tmp80)
    tmp82 = tmp81 * tmp1
    tmp83 = tmp82 + tmp3
    tmp84 = libdevice.tanh(tmp83)
    tmp85 = tmp68 + tmp84
    tmp87 = tmp86 * tmp1
    tmp88 = tmp87 + tmp3
    tmp89 = libdevice.tanh(tmp88)
    tmp90 = tmp89 * tmp1
    tmp91 = tmp90 + tmp3
    tmp92 = libdevice.tanh(tmp91)
    tmp93 = tmp92 * tmp1
    tmp94 = tmp93 + tmp3
    tmp95 = libdevice.tanh(tmp94)
    tmp96 = tmp95 * tmp1
    tmp97 = tmp96 + tmp3
    tmp98 = libdevice.tanh(tmp97)
    tmp99 = tmp98 * tmp1
    tmp100 = tmp99 + tmp3
    tmp101 = libdevice.tanh(tmp100)
    tmp102 = tmp85 + tmp101
    tmp104 = tmp103 * tmp1
    tmp105 = tmp104 + tmp3
    tmp106 = libdevice.tanh(tmp105)
    tmp107 = tmp106 * tmp1
    tmp108 = tmp107 + tmp3
    tmp109 = libdevice.tanh(tmp108)
    tmp110 = tmp109 * tmp1
    tmp111 = tmp110 + tmp3
    tmp112 = libdevice.tanh(tmp111)
    tmp113 = tmp112 * tmp1
    tmp114 = tmp113 + tmp3
    tmp115 = libdevice.tanh(tmp114)
    tmp116 = tmp115 * tmp1
    tmp117 = tmp116 + tmp3
    tmp118 = libdevice.tanh(tmp117)
    tmp119 = tmp102 + tmp118
    tmp121 = tmp120 * tmp1
    tmp122 = tmp121 + tmp3
    tmp123 = libdevice.tanh(tmp122)
    tmp124 = tmp123 * tmp1
    tmp125 = tmp124 + tmp3
    tmp126 = libdevice.tanh(tmp125)
    tmp127 = tmp126 * tmp1
    tmp128 = tmp127 + tmp3
    tmp129 = libdevice.tanh(tmp128)
    tmp130 = tmp129 * tmp1
    tmp131 = tmp130 + tmp3
    tmp132 = libdevice.tanh(tmp131)
    tmp133 = tmp132 * tmp1
    tmp134 = tmp133 + tmp3
    tmp135 = libdevice.tanh(tmp134)
    tmp136 = tmp119 + tmp135
    tmp138 = tmp137 * tmp1
    tmp139 = tmp138 + tmp3
    tmp140 = libdevice.tanh(tmp139)
    tmp141 = tmp140 * tmp1
    tmp142 = tmp141 + tmp3
    tmp143 = libdevice.tanh(tmp142)
    tmp144 = tmp143 * tmp1
    tmp145 = tmp144 + tmp3
    tmp146 = libdevice.tanh(tmp145)
    tmp147 = tmp146 * tmp1
    tmp148 = tmp147 + tmp3
    tmp149 = libdevice.tanh(tmp148)
    tmp150 = tmp149 * tmp1
    tmp151 = tmp150 + tmp3
    tmp152 = libdevice.tanh(tmp151)
    tmp153 = tmp136 + tmp152
    tmp154 = tl.full([1], 0.1111111111111111, tl.float32)
    tmp155 = tmp153 * tmp154
    tl.store(out_ptr0 + (x2), tmp155, xmask)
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
        arg0_1, = args
        args.clear()
        assert_size_stride(arg0_1, (4096, 4096), (4096, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf4 = empty_strided_cuda((4094, 4094), (4094, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul, add, a, mul_1, add_1, a_1, mul_2, add_2, a_2, mul_3, add_3, a_3, mul_4, add_4, a_4, getitem, getitem_1, add_5, getitem_2, add_6, getitem_3, add_7, getitem_4, add_8, getitem_5, add_9, getitem_6, add_10, getitem_7, add_11, getitem_8, add_12, mul_5], Original ATen: [aten.mul, aten.add, aten.tanh, aten.slice]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_slice_tanh_0.run(arg0_1, buf4, 16760836, stream=raw_stream0)
            del arg0_1
        return (buf4, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    return [arg0_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
