
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/home/jnfkdsn/workspace/aicompiler-workspace/artifacts/inductor-opt/cache'
os.environ['TORCHINDUCTOR_FX_GRAPH_CACHE'] = '0'
os.environ['TORCHINDUCTOR_AUTOGRAD_CACHE'] = '0'
os.environ['TRITON_CACHE_DIR'] = '/home/jnfkdsn/workspace/aicompiler-workspace/artifacts/inductor-opt/cache/triton/0'
os.environ.pop('TORCHDYNAMO_REPRO_AFTER', None)
os.environ.pop('TORCHDYNAMO_REPRO_LEVEL', None)

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
import math
from math import inf
import torch._inductor.inductor_prims



import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config

torch._inductor.config.fx_graph_cache = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/home/jnfkdsn/workspace/aicompiler-workspace/artifacts/inductor-opt/u1/tone_box3x3_realized'
torch._inductor.config.deterministic = False
torch._inductor.config.triton.store_cubin = False
torch._inductor.config.loop_ordering_after_fusion = True
torch._inductor.config.realize_opcount_threshold = 8
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.enable_autograd_cache = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = True
torch._functorch.config.selective_decompose = False




isolate_fails_code_str = None





if "__compile_source__" in globals():
    import inspect as __after_aot_inspect
    import linecache as __after_aot_linecache
    __after_aot_filename = __after_aot_inspect.currentframe().f_code.co_filename
    __after_aot_linecache.cache[__after_aot_filename] = (
        len(__compile_source__),
        None,
        __compile_source__.splitlines(True),
        __after_aot_filename,
    )
# torch version: 2.14.1+cu126
# torch cuda version: 12.6
# torch git version: 5c4886908584029761b579af026dcfb627c84070


# CUDA Info: 
# nvcc: NVIDIA (R) Cuda compiler driver 
# Copyright (c) 2005-2024 NVIDIA Corporation 
# Built on Thu_Mar_28_02:18:24_PDT_2024 
# Cuda compilation tools, release 12.4, V12.4.131 
# Build cuda_12.4.r12.4/compiler.34097967_0 

# GPU Hardware Info: 
# NVIDIA GeForce RTX 4060 Laptop GPU : 1 

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.reset_table()

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()



    def forward(self, arg0_1):
        mul = torch.ops.aten.mul.Tensor(arg0_1, 1.1);  arg0_1 = None
        add = torch.ops.aten.add.Tensor(mul, 0.05);  mul = None
        tanh = torch.ops.aten.tanh.default(add);  add = None
        mul_1 = torch.ops.aten.mul.Tensor(tanh, 1.1);  tanh = None
        add_1 = torch.ops.aten.add.Tensor(mul_1, 0.05);  mul_1 = None
        tanh_1 = torch.ops.aten.tanh.default(add_1);  add_1 = None
        mul_2 = torch.ops.aten.mul.Tensor(tanh_1, 1.1);  tanh_1 = None
        add_2 = torch.ops.aten.add.Tensor(mul_2, 0.05);  mul_2 = None
        tanh_2 = torch.ops.aten.tanh.default(add_2);  add_2 = None
        mul_3 = torch.ops.aten.mul.Tensor(tanh_2, 1.1);  tanh_2 = None
        add_3 = torch.ops.aten.add.Tensor(mul_3, 0.05);  mul_3 = None
        tanh_3 = torch.ops.aten.tanh.default(add_3);  add_3 = None
        mul_4 = torch.ops.aten.mul.Tensor(tanh_3, 1.1);  tanh_3 = None
        add_4 = torch.ops.aten.add.Tensor(mul_4, 0.05);  mul_4 = None
        tanh_4 = torch.ops.aten.tanh.default(add_4);  add_4 = None
        slice_1 = torch.ops.aten.slice.Tensor(tanh_4, 0, 0, -2)
        slice_2 = torch.ops.aten.slice.Tensor(slice_1, 1, 0, -2);  slice_1 = None
        slice_3 = torch.ops.aten.slice.Tensor(tanh_4, 0, 0, -2)
        slice_4 = torch.ops.aten.slice.Tensor(slice_3, 1, 1, -1);  slice_3 = None
        add_5 = torch.ops.aten.add.Tensor(slice_2, slice_4);  slice_2 = slice_4 = None
        slice_5 = torch.ops.aten.slice.Tensor(tanh_4, 0, 0, -2)
        slice_6 = torch.ops.aten.slice.Tensor(slice_5, 1, 2, 9223372036854775807);  slice_5 = None
        add_6 = torch.ops.aten.add.Tensor(add_5, slice_6);  add_5 = slice_6 = None
        slice_7 = torch.ops.aten.slice.Tensor(tanh_4, 0, 1, -1)
        slice_8 = torch.ops.aten.slice.Tensor(slice_7, 1, 0, -2);  slice_7 = None
        add_7 = torch.ops.aten.add.Tensor(add_6, slice_8);  add_6 = slice_8 = None
        slice_9 = torch.ops.aten.slice.Tensor(tanh_4, 0, 1, -1)
        slice_10 = torch.ops.aten.slice.Tensor(slice_9, 1, 1, -1);  slice_9 = None
        add_8 = torch.ops.aten.add.Tensor(add_7, slice_10);  add_7 = slice_10 = None
        slice_11 = torch.ops.aten.slice.Tensor(tanh_4, 0, 1, -1)
        slice_12 = torch.ops.aten.slice.Tensor(slice_11, 1, 2, 9223372036854775807);  slice_11 = None
        add_9 = torch.ops.aten.add.Tensor(add_8, slice_12);  add_8 = slice_12 = None
        slice_13 = torch.ops.aten.slice.Tensor(tanh_4, 0, 2, 9223372036854775807)
        slice_14 = torch.ops.aten.slice.Tensor(slice_13, 1, 0, -2);  slice_13 = None
        add_10 = torch.ops.aten.add.Tensor(add_9, slice_14);  add_9 = slice_14 = None
        slice_15 = torch.ops.aten.slice.Tensor(tanh_4, 0, 2, 9223372036854775807)
        slice_16 = torch.ops.aten.slice.Tensor(slice_15, 1, 1, -1);  slice_15 = None
        add_11 = torch.ops.aten.add.Tensor(add_10, slice_16);  add_10 = slice_16 = None
        slice_17 = torch.ops.aten.slice.Tensor(tanh_4, 0, 2, 9223372036854775807);  tanh_4 = None
        slice_18 = torch.ops.aten.slice.Tensor(slice_17, 1, 2, 9223372036854775807);  slice_17 = None
        add_12 = torch.ops.aten.add.Tensor(add_11, slice_18);  add_11 = slice_18 = None
        mul_5 = torch.ops.aten.mul.Tensor(add_12, 0.1111111111111111);  add_12 = None
        return (mul_5,)

def load_args(reader):
    buf0 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf0, (4096, 4096), is_leaf=True)  # arg0_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)