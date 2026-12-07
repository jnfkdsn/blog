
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
torch._inductor.config.trace.debug_dir = '/home/jnfkdsn/workspace/aicompiler-workspace/artifacts/inductor-opt/u1/reuse5'
torch._inductor.config.deterministic = False
torch._inductor.config.triton.store_cubin = False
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



    def forward(self, arg0_1, arg1_1, arg2_1, arg3_1, arg4_1):
        add = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        add_1 = torch.ops.aten.add.Tensor(add, arg2_1);  add = arg2_1 = None
        add_2 = torch.ops.aten.add.Tensor(add_1, arg3_1);  add_1 = arg3_1 = None
        add_3 = torch.ops.aten.add.Tensor(add_2, arg4_1);  add_2 = arg4_1 = None
        sin = torch.ops.aten.sin.default(add_3)
        view = torch.ops.aten.view.default(add_3, [16384, -1]);  add_3 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(view, [1]);  view = None
        return (sin, sum_1)

def load_args(reader):
    buf0 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf0, (16777216,), is_leaf=True)  # arg0_1
    buf1 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf1, (16777216,), is_leaf=True)  # arg1_1
    buf2 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf2, (16777216,), is_leaf=True)  # arg2_1
    buf3 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf3, (16777216,), is_leaf=True)  # arg3_1
    buf4 = reader.storage(None, 67108864, device=device(type='cuda', index=0))
    reader.tensor(buf4, (16777216,), is_leaf=True)  # arg4_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None)
        # mod(*args)