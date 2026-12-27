"""K uses 32 positions per codebook, V uses 32 channels. A residual of 32 positions."""
import torch
from history import group,sealed


def pack(q):
    return q[...,0::4] | q[...,1::4]<<2 | q[...,2::4]<<4 | q[...,3::4]<<6


def codes(q):
    return torch.stack([(q>>(2*i))&3 for i in range(4)],-1).flatten(-2)


def keys(x):
    q,b,s=group(x.unflatten(-2,(-1,32)).transpose(-2,-1))
    return pack(q.transpose(-2,-1).flatten(-3,-2)),b,s


def values(x):
    q,b,s=group(x.unflatten(-1,(-1,32)))
    return pack(q.flatten(-2)),b,s


def restore(parts,k):
    q,b,s=parts
    r=codes(q).float()
    if k:
        return (r.unflatten(-2,(-1,32))*s.unsqueeze(-2)+b.unsqueeze(-2)).half().flatten(-3,-2)
    return (r.unflatten(-1,(-1,32))*s.unsqueeze(-1)+b.unsqueeze(-1)).half().flatten(-2)


class History:
    def __init__(self):
        self.k,self.v,self.kt,self.vt=[],[],[],[]

    def push(self,k,v):
        self.kt.append(k.clone())
        self.vt.append(v.clone())
        if len(self.kt)==32:
            self.k.append(keys(torch.stack(self.kt)))
            self.kt.clear()
        if len(self.vt)>32:
            self.v.append(values(self.vt.pop(0)[None]))

    def read(self):
        def cat(groups,tail,is_key):
            return torch.cat([restore(z,is_key) for z in groups]+[a[None] for a in tail])
        return cat(self.k,self.kt,True),cat(self.v,self.vt,False)

    def bytes(self):
        stored=[t for item in self.k+self.v for t in item]+self.kt+self.vt
        return sum(t.nbytes for t in stored)


def charge(t):
    # One head, one layer, tightly packed, excluding allocator rounding and metadata.
    k=t//32*32
    v=max(t-32,0)
    return (k+v)*48+(2*t-k-v)*256


def reserve(t):
    # Two separate, 16-row page pools, plus two fixed staging areas of 32 rows.
    pages=t//32*2 + (max(t-32,0)+15)//16
    return 2*32*256+pages*(16*48+4)


if __name__=='__main__':
    torch.manual_seed(38)
    k,v=torch.randn(2,131,128).half()
    k[:32,0]=1.25
    v[0,:32]=-3.
    cache=History()
    for i,(a,b) in enumerate(zip(k,v),1):
        prev=(len(cache.k),len(cache.v))
        cache.push(a,b)
        x,y=cache.read()
        u,z=sealed(k[:i],v[:i])
        assert torch.equal(x,u) and torch.equal(y,z) and charge(i)==cache.bytes()
        if i in (1,16,31,32,33,63,64,65,96,97,128,129):
            print(i,len(cache.k)*32,len(cache.v),len(cache.kt),len(cache.vt),
                  len(cache.k)-prev[0],len(cache.v)-prev[1],cache.bytes(),reserve(i))
    for t in (64,96,4096,8192):
        print('length, logical, reserved, max sessions in 1 GiB for 28x8 independent heads',
              t,charge(t),reserve(t),2**30//(reserve(t)*28*8))
