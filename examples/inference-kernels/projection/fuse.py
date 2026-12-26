"""Keep both the residual and the normalized output. All storage BF16."""
from common import ROOT, torch, save, events, single, med
import sys
import triton
import triton.language as tl

@triton.jit
def residual(X, R, Z, S:tl.constexpr):
    p=tl.program_id(0)*S+tl.arange(0,S)
    tl.store(Z+p,tl.load(X+p)+tl.load(R+p))

@triton.jit
def rms(X,R,Z,W,Y,D:tl.constexpr,B:tl.constexpr,ADD:tl.constexpr):
    row=tl.program_id(0)*D
    j=tl.arange(0,B)
    ss=tl.full((B,),0.,tl.float32)
    f=tl.full((B,),0.,tl.float32)
    for i in range(D//B):
        p=row+i*B+j
        z=tl.load(X+p)
        if ADD:
            z=(z+tl.load(R+p)).to(tl.bfloat16)
            tl.store(Z+p,z)
        f=z.to(tl.float32)
        ss+=f*f
    inv=tl.rsqrt(tl.sum(ss,axis=0)/D+1e-6)
    if B==D:
        tl.store(Y+row+j,(f*inv).to(tl.bfloat16)*tl.load(W+j))
    else:
        # A program reads only the row it wrote. Barrier before changing access phase.
        tl.debug_barrier()
        for i in range(D//B):
            p=row+i*B+j
            v=tl.load(Z+p).to(tl.float32)
            tl.store(Y+p,(v*inv).to(tl.bfloat16)*tl.load(W+i*B+j))

@triton.jit
def swiglu(GU,Y,H:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    j=tl.program_id(1)*B+tl.arange(0,B)
    g=tl.load(GU+row*2*H+j).to(tl.float32)
    u=tl.load(GU+row*2*H+H+j)
    a=(g*tl.sigmoid(g)).to(tl.bfloat16)
    tl.store(Y+row*H+j,a*u)

def plan(x,r,w,mode):
    m,d=x.shape
    assert d in (2048,65536) and r.shape==x.shape and w.shape==(d,)
    assert all(t.is_contiguous() and t.dtype==torch.bfloat16 for t in (x,r,w))
    z,y=torch.empty_like(x),torch.empty_like(x)
    b=2048 if mode=='reload' else d
    def call():
        if mode=='separate':
            residual[(m*d//1024,)](x,r,z,1024)
        return rms[(m,)](x if mode!='separate' else z,r,z,w,y,d,b,mode!='separate',num_warps=4)
    h=call()
    return call,z,y,dict(regs=h.n_regs,spills=h.n_spills,smem=h.metadata.shared)

def test(m,d,profile):
    def random(*shape):
        return torch.randn(shape,device='cuda',dtype=torch.bfloat16)
    x,r,w=random(m,d),random(m,d),random(d)
    ref=x+r
    yref=(ref.float()*torch.rsqrt(ref.float().square().mean(-1,keepdim=True)+1e-6)).bfloat16()*w
    rows,fs={},{}
    names=['separate','fused','reload'] if d>2048 else ['separate','fused']
    for mode in names:
        f,z,y,stats=plan(x,r,w,mode)
        assert torch.equal(z,ref)
        torch.testing.assert_close(y,yref,atol=.032,rtol=.02)
        rows[mode]=dict(**stats,max_abs=(y-yref).abs().max().item())
        fs[mode]=single(f)
    if profile:
        launch=fs[{'narrow':'fused','wide':'fused'}.get(profile,profile)]
        launch(20)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        launch(32)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    samples=events(fs,repeat=60)
    print(m,d,rows,med(samples))
    return dict(m=m,d=d,stats=rows,samples_us=samples)

def gate(g,u):
    m,h=g.shape
    assert h%256==0 and g.shape==u.shape
    gu=torch.cat((g,u),dim=1)
    y=torch.empty_like(g, memory_format=torch.contiguous_format)
    def fused():
        swiglu[(m,h//256)](gu,y,h,256)
    def separate():
        return torch.nn.functional.silu(gu[:,:h])*gu[:,h:]
    fused()
    ref=separate()
    torch.testing.assert_close(y,ref,atol=.032,rtol=.02)
    return dict(rows=m,width=h,max_abs=(y-ref).abs().max().item(),
                samples_us=events(dict(separate=single(separate),fused=single(fused))))

@torch.inference_mode()
def real():
    from layer import get, IDS
    net,x,_,_=get()
    a=net.model.layers[0]
    values={}
    def capture(name):
        def hook(module,args,output):
            values[name]=(args[0][0],output[0])
        return hook
    handles=[m.register_forward_hook(capture(n)) for n,m in (
        ('o',a.self_attn.o_proj),('norm',a.post_attention_layernorm),
        ('g',a.mlp.gate_proj),('u',a.mlp.up_proj))]
    try:
        net.model(input_ids=torch.tensor([IDS],device=x.device),use_cache=False)
    finally:
        for h in handles:
            h.remove()
    f,z,y,_=plan(values['o'][1],x[0],a.post_attention_layernorm.weight,'fused')
    target,ref=values['norm']
    assert torch.equal(z,target)
    assert torch.equal(ref,values['g'][0]) and torch.equal(ref,values['u'][0])
    torch.testing.assert_close(y,ref,atol=.032,rtol=.02)
    return dict(source='model hooks',max_abs=(y-ref).abs().max().item(),
                gate=gate(values['g'][1],values['u'][1]))

if __name__=='__main__':
    torch.manual_seed(80)
    if len(sys.argv)>1:
        key=sys.argv[1]
        test(*( (4096,2048) if key in ('narrow','separate') else (128,65536) ),key)
    else:
        cases=[test(m,d,None) for m,d in [(19,2048),(4096,2048),(128,65536)]]
        save('fusion',triton=triton.__version__,cases=cases,first_layer=real())
