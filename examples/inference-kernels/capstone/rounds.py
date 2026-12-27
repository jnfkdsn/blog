"""A frozen prefix, trial writes to a fresh suffix, publication, then a forced successor.
Optional dependency: XFER=/path/to/inference-systems/transfer. No change to that package.
"""
import copy
import os
import sys
from types import SimpleNamespace
from fixture import Base, bits, integers, metadata, metrics, preflight, reference, save, torch
from edit_fa2 import trial
from forecast import CASES
from layer import IDS, REV, get
sys.path.insert(0,os.environ["XFER"])
from capture_dense import Forward
from engine.device_pages import Batch, Store, append


def distance(a,b):
    p,q = a.double().softmax(-1),b.double().softmax(-1)
    vals,ids = q[0].topk(3)
    return dict(peaks=[ids.tolist(),vals.tolist(),b[0,ids].tolist()],tv=((p-q).abs().sum(-1)/2).tolist(), top=b.argmax(-1).tolist(),
                changed=(a!=b).sum(-1).tolist())


class Run:
    def __init__(self,net,old=False):
        self.net = net
        self.alt = trial()[0]
        self.end = [1025,3073] if old else CASES["middle"]
        self.start = [1024,3070] if old else [n-1 for n in self.end]
        self.ids = [[IDS[(i if b==0 or i<16 else 3*i+5+7*(b-1))%len(IDS)] for i in range(n+1)]
                    for b,n in enumerate(self.end)]
        count = sum((n+16)//16 for n in self.end)-len(self.end)+1
        order = torch.randperm(count,generator=torch.Generator().manual_seed(912)).tolist()
        self.store = Store(net,order)
        work = torch.empty(64<<20,dtype=torch.uint8,device="cuda")
        pool = self.store.pool
        pool.open(0)
        append(net,self.store,work,[0],[self.ids[0][:16]])
        for b in range(1,len(self.end)):
            pool.fork(0,b)
        for b,end in enumerate(self.start):
            for t in range(16,end,256):
                append(net,self.store,work,[b],[self.ids[b][:min(t+256,end)]],projection="none")
        self.pool = copy.deepcopy(pool)

    def spans(self,tables,starts):
        return [(SimpleNamespace(ids=torch.tensor([ids[:t.length]],device="cuda")),s,t.length)
                for ids,s,t in zip(self.ids,starts,tables,strict=True)]

    def reserve(self,second):
        if not second:
            self.store.pool = copy.deepcopy(self.pool)
        starts = self.end if second else self.start
        return [self.store.pool.reserve(b,n+int(second)-s,self.store.copy)
                for b,(n,s) in enumerate(zip(self.end,starts))]

    def prepare(self,key,tables,work,second=False):
        spans = self.spans(tables,self.end if second else self.start)
        cls = self.alt if key=="trial" else Base
        class Reader(Batch):
            def plan(self):
                if key=="16":
                    self.op.plan(*self.args,16,8,128,16,causal=True,
                                 q_data_type=torch.bfloat16,kv_data_type=torch.bfloat16,
                                 fixed_split_size=16)
                elif cls is Base:
                    super().plan()
                else:
                    # Reuse the allocated buffers. No second allocation or copy of the KV pool.
                    self.op.__class__ = cls
                    super().plan()
        op = Reader(self.store,spans,tables,work,direct=True)
        return op,Forward(spans,paged=op)

    def commit(self,tables):
        torch.cuda.synchronize()
        for b,table in enumerate(tables):
            self.store.pool.finish(b,table)


def check_indices(tables,starts,op,f):
    q,kv,p,last = [x.tolist() for x in op.args]
    slots,rows = [],[]
    for b,(t,s) in enumerate(zip(tables,starts)):
        assert t.pages==tuple(p[kv[b]:kv[b+1]])
        assert last[b]==(t.length-1)%16+1 and q[b+1]-q[b]==t.length-s
        for j in range(s,t.length):
            slots.append((p[kv[b]+j//16],j%16))
            rows.append(j)
    assert rows==f.pos[0].tolist()
    assert slots==list(zip(*[x.tolist() for x in op.where])) and len(set(slots))==len(slots)
    return dict(q=q,kv=kv,last=last,slots=slots,rows=rows)


def trace(run,op,f,tables,starts):
    desc = check_indices(tables,starts,op,f)
    tensors = []
    def read(i,q,k,v):
        cache = op.store.kv[i]
        op.write(cache,k,v)
        page,slot = op.where
        assert torch.equal(cache[page,0,slot],k) and torch.equal(cache[page,1,slot],v)
        y,z = op.op.run_return_lse(q,cache)
        tensors.append((q,k,v,y,z))
        return y.reshape(len(y),-1)
    f.paged = read
    logits = f(run.net)
    assert torch.isfinite(logits).all()
    # Recompute the first request at each depth, using exactly the prefix read on this path.
    # In both tests this request has ONE new query. No future row is visible.
    assert tables[0].length==starts[0]+1
    errors = []
    for layer,(q,k,v,y,z) in zip(op.store.kv,tensors,strict=True):
        kv = layer[list(tables[0].pages)].transpose(1,2).reshape(-1,2,8,128)[:tables[0].length]
        gold = reference(q[0],kv)
        rel = ((y[0]-gold[0]).norm()/gold[0].norm()).item()
        errors.append(dict(rel=rel,**metrics(y[0],z[0],gold)))
    return logits,tensors,dict(index=desc,first=errors,plan=metadata(op.op))


def compare(ts,us):
    return [dict(zip(("q","k","v","out","lse"),[bits(x[0],y[0]) for x,y in zip(t,u)]))
            for t,u in zip(ts,us,strict=True)]


def cross(r,variant):
    work = torch.empty(64<<20,dtype=torch.uint8,device="cuda")
    initial = r.store.kv.clone()
    base,records = {},{}
    firsts = {}
    for writer in ("native",variant):
        for reader in ("native",variant):
            r.store.kv.copy_(initial)
            for step,key in enumerate((writer,reader)):
                tabs = r.reserve(step)
                op,f = r.prepare(key,tabs,work,second=step)
                before = r.store.kv.clone()
                score,states,info = trace(r,op,f,tabs,r.end if step else r.start)
                page,slot = op.where
                before[:,page,:,slot] = r.store.kv[:,page,:,slot]
                assert torch.equal(before.view(torch.int16),r.store.kv.view(torch.int16))
                del before
                r.commit(tabs)
                fixed = base.setdefault(step,(score,states,info["index"]))
                assert info["index"]==fixed[2]
                info.update(distance=distance(fixed[0],score),layer=compare(fixed[1],states))
                if not step:
                    firsts[writer] = info
                else:
                    records[writer+"_"+reader] = info
    out = dict(first=firsts,second=records)
    if variant=="16":
        # Which stored layers can change the next distribution? Keep only the edited
        # suffix of one layer, all the other layers from the native writer.
        op,f = r.prepare("native",tabs,work,second=True)
        src = r.store.kv
        alt = src.clone()
        slots = firsts["native"]["index"]["slots"]
        for j,(p,s) in enumerate(slots):
            for i,(_,k,v,_,_) in enumerate(base[0][1]):
                src[i,p,0,s] = k[j]
                src[i,p,1,s] = v[j]
        assert torch.equal(f(r.net),base[1][0])
        experiments = []
        for i,(_,k,v,_,_) in enumerate(base[0][1]):
            for p,s in slots:
                src[i,p,:,s] = alt[i,p,:,s]
            experiments.append(distance(base[1][0],f(r.net)))
            for j,(p,s) in enumerate(slots):
                src[i,p,0,s] = k[j]
                src[i,p,1,s] = v[j]
        out["one_layer_only"] = experiments
    save("localize" if variant=="16" else "successor",rev=REV,lengths=r.end,
         forced=[x[-1] for x in r.ids],**out)


if __name__=="__main__":
    with torch.inference_mode():
        preflight(5900)
        old = sys.argv[1]=="old"
        assert old or sys.argv[1]=="new"
        cross(Run(get()[0],old),"16" if old else "trial")
