"""Rotate Q, scatter K and V from strided views, then consume that history."""
from common import torch, save, events, med, single
from layer import get, IDS
import triton
import triton.language as tl

@triton.jit
def scatter(Q,K,V,C,S,POS,SLOT,O,KC,VC,LD:tl.constexpr):
    i,h=tl.program_id(0),tl.program_id(1)
    j=tl.arange(0,64)
    p=tl.load(POS+i)*128+j
    c=tl.load(C+p)
    s=tl.load(S+p)
    a=tl.load(Q+i*LD+h*128+j)
    b=tl.load(Q+i*LD+h*128+j+64)
    off=i*2048+h*128+j
    tl.store(O+off,a*c-b*s)
    tl.store(O+off+64,b*c+a*s)
    if h<8:
        a=tl.load(K+i*LD+h*128+j)
        b=tl.load(K+i*LD+h*128+j+64)
        dst=tl.load(SLOT+i)*1024+h*128+j
        tl.store(KC+dst,a*c-b*s)
        tl.store(KC+dst+64,b*c+a*s)
        u=tl.arange(0,128)
        tl.store(VC+tl.load(SLOT+i)*1024+h*128+u,tl.load(V+i*LD+h*128+u))

def rotate(x,c,s):
    a,b=x.chunk(2,-1)
    return x*c+torch.cat((-b,a),-1)*s

def attend(q,k,v):
    scores=torch.einsum('hd,thd->ht',q.double(),k.double().repeat_interleave(2,1))/128**.5
    return torch.einsum('ht,thd->hd',scores.softmax(-1),v.double().repeat_interleave(2,1))

@torch.inference_mode()
def run():
    net,x,cos,sin=get()
    a=net.model.layers[0]
    h=a.input_layernorm(x[0])
    q=a.self_attn.q_norm(a.self_attn.q_proj(h).view(-1,16,128))
    k=a.self_attn.k_norm(a.self_attn.k_proj(h).view(-1,8,128))
    v=a.self_attn.v_proj(h).view(-1,8,128)
    qr,kr=[rotate(t,cos[0,:,None],sin[0,:,None]) for t in (q,k)]
    # Position 18 is a genuine later query. Write [0,18) in a different batch order.
    perm=[*range(8,16),*range(8),16,17]
    pos=torch.tensor(perm,device='cuda')
    page=[3,0,2]
    slot=[page[i//8]*8+i%8 for i in range(18)]
    assert len(set(slot))==18 and min(slot)>=0 and max(slot)<32
    addr=torch.tensor(slot,device='cuda')
    slots=addr[pos]
    packed=torch.cat([z.flatten(1) for z in (q,k,v)],1)[pos]
    qv,kv,vv=[a.view(len(pos),-1,128) for a in packed.split([2048,1024,1024],1)]
    assert all(z.stride()==(4096,128,1) for z in (qv,kv,vv))
    out=torch.empty_like(qv,memory_format=torch.contiguous_format)
    kc=torch.full((32,8,128),torch.nan,device='cuda',dtype=q.dtype)
    vc=torch.full_like(kc,torch.nan)
    def fused():
        scatter[(18,16)](qv,kv,vv,cos,sin,pos,slots,out,kc,vc,4096)
    fused()
    bad=list(set(range(32))-set(slot))
    assert kc[bad].isnan().all() and vc[bad].isnan().all()
    assert torch.equal(vc[addr],v[:-1])
    for u,r in [(out,qr[pos]),(kc[addr],kr[:-1])]:
        torch.testing.assert_close(u,r,atol=.032,rtol=.02)
    # Causal query at p=18 uses 18 cached entries and the new K,V from the reference.
    def check(indices):
        return attend(qr[-1],torch.cat((kc[indices],kr[-1:])),torch.cat((vc[indices],v[-1:])))
    ref=attend(qr[-1],kr,v)
    diff=lambda u:(ref-u).abs().max().item()
    error=diff(check(addr))
    swapped=addr.clone()
    swapped[8]=addr[7]
    wrong=diff(check(swapped))
    assert wrong>error and error<.02
    c,s=cos[0,pos,None],sin[0,pos,None]
    def separate():
        out.copy_(rotate(qv,c,s))
        kc.index_copy_(0,slots,rotate(kv,c,s))
        vc.index_copy_(0,slots,vv)
    row=dict(positions=perm,slots=slots.tolist(),q_stride=qv.stride(),
             q_abs=(out-qr[pos]).abs().max().item(),k_abs=(kc[addr]-kr[:-1]).abs().max().item(),
             next_abs=error,duplicate_slot_abs=wrong,unused=len(bad),query=18)
    # Hold the page table and arithmetic expression fixed. Change contraction only.
    scatter[(18,16)](qv,kv,vv,cos,sin,pos,slots,out,kc,vc,4096,enable_fp_fusion=False)
    row['no_contraction']=dict(q_abs=(out-qr[pos]).abs().max().item(),
        k_abs=(kc[addr]-kr[:-1]).abs().max().item(),next_abs=diff(check(addr)))
    torch.testing.assert_close(kc[addr],kr[:-1],atol=.032,rtol=.02)
    print(row)
    samples=events(dict(eager=single(separate),triton=single(fused)))
    print(med(samples))
    save('history',triton=triton.__version__,ids=IDS,comparison=row,samples_us=samples)

if __name__=='__main__':
    run()
