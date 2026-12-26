"""Check masked prefill, then vary only the upper bound of the K loop."""
import sys
from kernels import *
from measure import *
from sweep import local
import math


def run(h,kv,r,n,offset,d,m=64):
    q = torch.randn(h,r,d,device='cuda',dtype=torch.bfloat16)
    k,v = torch.randn(2,kv,n,d,device='cuda',dtype=q.dtype)
    y = torch.empty_like(q)
    z = torch.empty(h,r,device=q.device)
    def call(skip):
        return prefill[(triton.cdiv(r,m),h)](q,k,v,y,z,r,n,offset,h//kv,d,m,64,skip,
                                             num_warps=4,num_stages=2)
    def dense():
        # Baseline timing uses BF16 matrices. The oracle below uses FP64.
        scores = q@k.transpose(1,2) / math.sqrt(d)
        weights = scores.masked_fill(~mask,-torch.inf).softmax(-1)
        return weights@v
    mask=torch.arange(r,device='cuda')[:,None]+offset>=torch.arange(n,device='cuda')
    s=q.double()@k.double().repeat_interleave(h//kv,0).transpose(1,2)/math.sqrt(d)
    s.masked_fill_(~mask,-torch.inf)
    ref=s.softmax(-1).nan_to_num()@v.double().repeat_interleave(h//kv,0)
    l=s.logsumexp(-1)
    ok=l.isfinite()
    record=dict(shape=[h,kv,r,n,offset,d,m],pairs=int(mask.sum()))
    for skip in (False,True):
        y.fill_(torch.nan)
        z.fill_(torch.nan)
        obj=call(skip)
        assert torch.equal(~ok,torch.isneginf(z)) and (y[~ok]==0).all()
        assert diff(y,ref)<.03 and diff(z[ok].double()*math.log(2),l[ok])<1e-4
        if not skip:
            old=(y.clone(),z.clone())
        else:
            assert torch.equal(y,old[0]) and torch.equal(z,old[1])
        record[str(skip)]=dict(error=diff(y,ref),lse=diff(z[ok].double()*math.log(2),l[ok]),
                               regs=obj.n_regs,shared=obj.metadata.shared,spills=obj.n_spills,
                               tiles=h*sum(triton.cdiv(min(n,max(0,i+m+offset)) if skip else n,64)
                                           for i in range(0,r,m)))
        if n==1024:
            path=ROOT/f'prefill-{m}-{skip}.cubin'
            path.write_bytes(obj.asm['cubin'])
    if n==1024:
        assert diff(dense(),ref)<.03
        if len(sys.argv)>1 and m==64:
            fn={'full':lambda:call(False),'skip':lambda:call(True),'dense':dense}[sys.argv[1]]
            fn()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            for _ in range(16):
                fn()
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            raise SystemExit()
        record['times']=sample({name:graph(f) for name,f in
                                [('full',lambda:call(False)),('skip',lambda:call(True)),('dense',dense)]})
        record['median']=med(record['times'])
    return record


@torch.inference_mode()
def main():
    preflight()
    tests=[run(1,1,143,75,-68,64),run(6,2,65,193,128,128),
           run(8,8,1024,1024,0,64),run(8,8,1024,1024,0,64,32)]
    q=torch.randn(1,3,64,device='cuda',dtype=torch.bfloat16)
    k,v=torch.randn(2,1,1,129,64,device='cuda',dtype=q.dtype)
    q[0,0].fill_(32)
    k[0,0,-1].fill_(32)
    edge={}
    for parts in (3,5):
        op=Split(q,k,v,parts)
        out=op()
        edge[str(parts)]=local(op,q,k,v)
        assert torch.equal(out[0,0],v[0,0,-1]) and edge[str(parts)]['total']<.01
    save('forward',tests=tests,extreme=edge)


if __name__=='__main__':
    main()
