"""SM89: distinguish operands supplied to Triton from instructions in the binary."""
from pathlib import Path
import json
import os
import torch
import triton
import triton.language as tl
from bench import device,rel


def e2(x):
    # Finite E2M1. Midpoint of code i and i+1 rounds to the even code.
    grid=x.new_tensor([0,.5,1,1.5,2,3,4,6])
    cut=(grid[1:]+grid[:-1])/2
    i=torch.bucketize(x.abs().contiguous(),cut)
    i+=((i%2==1)&(x.abs()==cut[i.clamp_max(6)])&(i<7)).long()
    return i.byte() | (x.signbit().byte()<<3), grid[i]*torch.where(x.signbit(),-1.,1.)


def pairs(code):
    return (code[:,::2] | (code[:,1::2]<<4)).contiguous()


def cast(x,fmt):
    width=128 if fmt=='group' else (16 if fmt=='nv' else 32)
    a=x.unflatten(1,(-1,width))
    high=a.abs().amax(2)
    assert high.min()>0
    if fmt=='group':
        sf=high/448
        scale=sf
    elif fmt=='nv':
        outer=x.abs().max()/(448*6)
        scale=(high/6/outer).clamp(max=448).to(torch.float8_e4m3fn)
        sf=outer*scale.float()
        # Inputs here have positive nonzero stored scales.
        assert sf.min()>0
    else:
        # frexp avoids rounding a peak just above a power-of-two boundary
        # onto that boundary in log2(). The two maxima have mantissas .75/.875.
        mant,exp=torch.frexp(high)
        is4=fmt=='mx4'
        e=exp-(3 if is4 else 9)+(mant>(.75 if is4 else .875)).int()
        # This SM89 dot_scaled path cannot consume exponent byte zero.
        assert e.min()>=-126 and e.max()<=127
        scale=(e+127).byte()
        sf=torch.exp2(e.float())
        assert (high.double()<=sf.double()*(6 if is4 else 448)).all()
    u=(a/sf[:,:,None]).reshape_as(x)
    if fmt in ('mx4','nv'):
        c,z=e2(u)
        q=pairs(c)
    else:
        q=u.clamp(-448,448).to(torch.float8_e4m3fn)
        z=q.float()
    fp=(z.reshape_as(a).double()*sf[...,None]).reshape_as(x)
    return q.contiguous(),scale.contiguous(),fp


@triton.jit
def mm(A,B,S,T,Y,FORMAT:tl.constexpr):
    m=tl.arange(0,32)
    n=tl.arange(0,64)
    acc=tl.zeros((32,64),tl.float32)
    width:tl.constexpr=64 if FORMAT=='mx4' else 128
    for j in range(4):
        if FORMAT=='group':
            k=j*128+tl.arange(0,128)
            a=tl.load(A+m[:,None]*512+k[None,:])
            b=tl.load(B+n[:,None]*512+k[None,:])
            u=tl.load(S+m*4+j)
            v=tl.load(T+n*4+j)
            acc+=tl.dot(a,tl.trans(b))*(u[:,None]*v[None,:])
        else:
            k=j*width+tl.arange(0,width)
            a=tl.load(A+m[:,None]*4*width+k[None,:])
            b=tl.load(B+n[:,None]*4*width+k[None,:])
            idx=j*4+tl.arange(0,4)
            u=tl.load(S+m[:,None]*16+idx[None,:])
            v=tl.load(T+n[:,None]*16+idx[None,:])
            if FORMAT=='mx4':
                acc=tl.dot_scaled(a,u,'e2m1',tl.trans(b),v,'e2m1',acc)
            else:
                acc=tl.dot_scaled(a,u,'e4m3',tl.trans(b),v,'e4m3',acc)
    tl.store(Y+m[:,None]*64+n[None,:],acc)


def run():
    env=device(3737,700)
    assert env['sm']==[8,9]
    dump=os.getenv('DUMP_LAYOUT')
    x=torch.randn(32,512,device='cuda')
    w=torch.randn(64,512,device='cuda')
    x[::2,::67]*=19
    w[::3,::95]*=7
    orig=x.double()@w.double().T
    rows={}
    for fmt in ('group','mx8','mx4','nv'):
        a,u,xa=cast(x,fmt)
        b,v,wb=cast(w,fmt)
        ref=xa@wb.T
        row=dict(storage=a.nbytes+u.nbytes+(4 if fmt=='nv' else 0),
                 quant=rel(ref,orig),first=u[0].float().tolist(),bytes0=a[0,:8].view(torch.uint8).tolist())
        rows[fmt]=row
        if fmt=='nv':
            # Only test the codec and byte addresses, not a native NVFP4 instruction.
            from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
                break_fp4_bytes,convert_swizzled_to_linear,ref_nvfp4_quant)
            for t,packed,sf,decoded in [(x,a,u,xa),(w,b,v,wb)]:
                factor=(448*6)/t.abs().max()
                z,scale=ref_nvfp4_quant(t,factor,16)
                assert torch.equal(z.view_as(t),break_fp4_bytes(packed,torch.float32))
                assert torch.equal(scale,sf.float())
                staged=torch.zeros(128,32,device='cuda',dtype=torch.uint8)
                staged[:len(t)]=sf.view(torch.uint8)
                raw=staged.view(1,4,32,8,4).permute(0,3,2,1,4).contiguous()
                restored=convert_swizzled_to_linear(raw,len(t),512,16)
                assert torch.equal(restored,sf.view(torch.uint8))
                y=(z.view(len(t),32,16)*scale[...,None]/factor).reshape_as(t)
                torch.testing.assert_close(y,decoded.float(),rtol=2.e-6,atol=1.e-6)
            continue
        y=torch.empty(32,64,device='cuda')
        compiled=mm[(1,)](a,b,u,v,y,fmt,num_warps=4)
        row.update(execution=rel(y,ref),end=rel(y,orig),
                   ops=sorted(set(line.strip().split()[0] for line in compiled.asm['ptx'].splitlines()
                                  if line.strip().startswith('mma.sync'))))
        assert row['execution']<1.e-3
        if dump:
            (Path(dump)/(fmt+'.cubin')).write_bytes(compiled.asm['cubin'])
            (Path(dump)/(fmt+'.ptx')).write_text(compiled.asm['ptx'])
    return dict(env=env,rows=rows)


if __name__=='__main__':
    print(json.dumps(run()))
