"""Compare concrete weight-only, W8A8 and FP16 paths. Data and codebooks are shared."""
import argparse
import json
import torch
import triton
import triton.language as tl
import vllm
from vllm import _custom_ops as ops
from vllm.scalar_type import scalar_types
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_permute_scales, marlin_make_workspace_new)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
    get_weight_perm, marlin_weights)
from bench import device, kernels, measure, rel


@triton.jit
def restore(Q,S,Y, GROUP:tl.constexpr):
    p = tl.program_id(0)*1024 + tl.arange(0,1024)
    q = tl.load(Q+p//2).to(tl.int32)
    code = (q >> ((p%2)*4)) & 15
    tl.store(Y+p,(code-8).to(tl.float16)*tl.load(S+p//GROUP))


def encode(w, g=128):
    t = w.float().reshape(*w.shape[:-1],-1,g)
    s = (t.abs().amax(-1)/7).clamp_min(2**-14).half()
    c = (t/s.float().unsqueeze(-1)).round().clamp(-7,7).int()+8
    return c.view(w.shape), s


def marlin(c,s):
    n,k=c.shape
    w4=marlin_weights(c.T.contiguous(),k,n,4,get_weight_perm(4))
    sw=marlin_permute_scales(s.T.contiguous(),k,n,k//s.size(-1))
    locks=marlin_make_workspace_new(w4.device)
    def run(x):
        return ops.gptq_marlin_gemm(x,None,w4,None,sw,None,None,None,None,locks,
                    scalar_types.uint4b8,len(x),n,k,True,False,True)
    return run


def quant8(w):
    s=(w.float().abs().amax(1,keepdim=True)/127).clamp_min(1.e-10)
    return (w.float()/s).round().clamp(-127,127).to(torch.int8), s


def paths(w):
    n,k = w.shape
    assert k%128==0 and n*k%1024==0
    c,s = encode(w)
    q = (c[:,::2] | (c[:,1::2]<<4)).to(torch.uint8).contiguous()
    ref = ((c.view(n,-1,128)-8).half()*s[:,:,None]).view(n,k)
    def materialize():
        out=torch.empty_like(w)
        restore[(n*k//1024,)](q,s,out,128)
        return out
    assert torch.equal(materialize(),ref)
    return ref, materialize, marlin(c,s), quant8(w)


def for_input(x, w, prep):
    ref, materialize, fused, (b,sw) = prep
    qx,sx,_ = ops.scaled_int8_quant(x)
    def mm(a,sa):
        return ops.cutlass_scaled_mm(a,b.T,sa,sw.T,torch.float16)
    def dynamic():
        a,sa,_ = ops.scaled_int8_quant(x)
        return mm(a,sa)
    functions = dict(fp16=lambda: x@w.T, cached=lambda: x@ref.T,
                     unpack=lambda: x@materialize().T, marlin=lambda: fused(x),
                     int8=lambda: mm(qx,sx), dynamic=dynamic)
    return functions, qx, sx


def run():
    env=device(3536,1400)
    assert env['sm']==[8,9], 'These vLLM paths and instruction checks target SM89'
    n,k=6144,2048
    x0=torch.randn(512,k,device='cuda',dtype=torch.float16)
    w=(torch.randn(n,k,device='cuda')/k**.5).half()
    prep=paths(w)
    fp,_,_,(q,sw)=prep
    data={}
    for m in [1,8,16,32,64,128,256,512]:
        x=x0[:m]
        fn,a,s=for_input(x,w,prep)
        if args.profile:
            if m==args.rows:
                f=fn[args.profile]
                for _ in range(6):
                    f()
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                for _ in range(8):
                    f()
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
                return
            continue
        ref=x.float()@w.float().T
        z4=x.float()@fp.float().T
        z8=(a.float()@q.float().T)*s*sw.T
        assert torch.equal(fn['unpack'](),fn['cached']())
        assert torch.equal(fn['int8'](),fn['dynamic']())
        out={name: f() for name,f in fn.items()}
        err={name:rel(y,ref) for name,y in out.items()}
        same=dict(marlin=rel(out['marlin'],z4),cached=rel(out['cached'],z4),
                  int8=rel(out['int8'],z8))
        assert max(same.values())<0.003, same
        data[m]=dict(time=measure(fn),rel=err,same=same)
        if m in (1,32,128):
            data[m]['kernels']={name:kernels(f) for name,f in fn.items()}
    # Force a documented backend change without changing the reduction length.
    x=x0[:32]
    a,s,_=ops.scaled_int8_quant(x)
    def narrow():
        return ops.cutlass_scaled_mm(a,q[:-2].T,s,sw[:-2].flatten(),torch.float16)
    # Same physical order as the flat vector, different shape. This branch
    # rejects [1,N] even though the aligned CUTLASS call above accepts it.
    try:
        ops.cutlass_scaled_mm(a,q[:-2].T,s,sw[:-2].T,torch.float16)
        rejected=False
    except AssertionError:
        rejected=True
    bound=rel(narrow(),(a.float()@q[:-2].float().T)*s*sw[:-2].T)
    assert bound < 0.003
    return dict(env=env,vllm=vllm.__version__,n=n,k=k,data=data,
                narrow=dict(n=n-2,rejected_row=rejected,kernels=kernels(narrow),rel=bound))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',choices=['fp16','unpack','marlin','int8','dynamic'])
    parser.add_argument('--rows',type=int,choices=[1,32,128],default=32)
    args=parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    result=run()
    if result:
        print(json.dumps(result))
