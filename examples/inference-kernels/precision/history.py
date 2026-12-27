"""Affine 2-bit groups. The stored origin and step are rounded before coding."""
import torch


def group(x):
    assert x.shape[-1]==32 and x.dtype==torch.float16
    origin=x.amin(-1)
    span=x.amax(-1).float()-origin.float()
    step=(span/3).half()
    step=torch.where(step==0,1.,step)
    q=((x.float()-origin[...,None])/step[...,None]).round().clamp(0,3).byte()
    return q,origin,step


def unpacked(x,axis):
    # Compare histories at equal logical length, no temporal lookahead in decoding.
    a=x.transpose(-2,-1) if axis=='time' else x
    assert a.shape[-1]%32==0
    q,b,s=group(a.unflatten(-1,(-1,32)))
    z=(q.float()*s[...,None]+b[...,None]).half().flatten(-2)
    return z.transpose(-2,-1) if axis=='time' else z


def sealed(k,v,r=32):
    # This policy seals a whole key slab, but only one additional value row at a time.
    t=k.size(-2)
    u=t//r*r
    j=max(0,t-r)
    assert r%32==0 and k.shape==v.shape
    a=torch.cat((unpacked(k[...,:u,:],'time'),k[...,u:,:]),-2) if u else k
    b=torch.cat((unpacked(v[...,:j,:],'channel'),v[...,j:,:]),-2) if j else v
    return a,b
