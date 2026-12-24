"""Replay a beam gather, fork tail slots, then consume the children."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.pages import Pool
from engine.inflight import Job, Batch, MiniPages
from engine.mini import build
from search import top
from fractions import Fraction


@torch.inference_mode()
def experiment(weights, reverse, serial=False, materialize=False):
    model=build()
    pool=Pool(6,2)
    occupancy=[]
    store=MiniPages(model,pool)
    copies=[]
    payload=0
    known={'A':[2,5,7], 'B':[2,5,8]}

    def copy(src,dst,n):
        nonlocal payload
        for i in range(n):
            source=store.memory[src,i]
            if materialize:
                target=tuple(tuple(x.clone() for x in layer) for layer in source)
                for before,after in zip(source,target):
                    for x,y in zip(before,after):
                        assert x.data_ptr()!=y.data_ptr() and torch.equal(x,y)
                        payload+=y.numel()*y.element_size()
                store.memory[dst,i]=target
        if not materialize:
            store.copy(src,dst,n)
            assert all(store.memory[src,i] is store.memory[dst,i] for i in range(n))
        copies.append((src,dst,n))

    def append(order,turn):
        jobs=[]
        for k in order:
            start=pool.current((k,0)).length
            ids=tuple(known[k][start:])
            jobs.append(Job((k,0),start,ids,pool.reserve((k,0),len(ids),copy)))
        occupancy.append(6-len(pool.free()))
        batch=Batch(turn,tuple(jobs))
        _,logits=store.execute(batch)
        pos=0
        for job in jobs:
            raw,kv=model(torch.tensor([known[job.owner[0]]]))
            s=len(job.ids)
            torch.testing.assert_close(raw[0,job.start:],logits[pos:pos+s],atol=1e-12,rtol=0)
            torch.testing.assert_close(kv,store.history(job.draft,job.draft.length),atol=1e-12,rtol=0)
            pos+=s
            pool.finish(job.owner,job.draft)
        return [int(x.argmax()) for x in logits]

    # Two already confirmed length-3 parents. Share their first full page.
    pool.open(('A',0))
    append(['A'],0)
    pool.fork(('A',0),('B',0),length=2)
    append(['B'],1)
    parents=['A','B']
    children=[]
    for i,j in top([Fraction(n,100) for n in weights],2):
        k=parents[i]+str(j)
        children.append(k)
        pool.fork((parents[i],0),(k,0))
        known[k]=known[parents[i]]+[j]
    for k in parents:
        pool.drop((k,0))
    if reverse:
        children.reverse()
    def tables():return {k:pool.current((k,0)).pages for k in children}
    print("fork",tables(),"serial",serial)
    assert set(children)==({'A0','B0'} if weights[0]==30 else {'A0','A1'})
    occupancy.clear()
    out=[append([child],i+2)[0] for i,child in enumerate(children)] if serial else append(children,2)
    print("after",tables(),"copy",copies,"predictions",dict(zip(children,out)))
    print('fork step peak',max(occupancy),'cloned payload bytes',payload)
    assert max(occupancy)==(4 if weights[0]==45 and not serial else 3)
    assert (payload>0)==(materialize and bool(copies))
    assert len(copies)==int(weights[0]==45)*(1 if serial else 2)
    for k in children:
        known[k].append(9)  # common probe, not a search result
    occupancy.clear()
    read=append(children,4)
    assert occupancy==[5]
    print('probe step peak',max(occupancy))
    for k in children:
        pool.drop((k,0))
    assert len(pool.free())==6
    print("probe",dict(zip(children,read)))
    return dict(zip(children,zip(out,read)))


if __name__=='__main__':
    for values in [(30,25,44,1),(45,35,15,5)]:
        normal=experiment(values,False)
        swapped=experiment(values,True)
        assert normal==swapped
        if values[0]==45:
            apart=experiment(values,False,True)
            assert normal==apart
            assert normal==experiment(values,False,materialize=True)
            assert normal==experiment(values,False,serial=True,materialize=True)
