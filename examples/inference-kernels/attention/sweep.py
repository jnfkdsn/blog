"""Run train first; freeze predictions before measuring the untouched cases."""
from measure import *
from policy import TRAIN, TEST, choices, decide, default, LIMIT
import math
from kernels import Split
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa


def random(b,n):
    q=torch.randn(b,15,64,device='cuda',dtype=torch.bfloat16)
    k,v=torch.randn(2,b,5,n,64,device='cuda',dtype=q.dtype).unbind()
    return q,k,v


def reference(q,k,v):
    b,h,d=q.shape
    group=q.double().reshape(b,k.size(1),h//k.size(1),d)
    score=(group@k.double().transpose(-1,-2))/8
    return (score.softmax(-1)@v.double()).reshape(q.shape), score.logsumexp(-1)


def local(op,q,k,v):
    """Locate first observable differences and propagate the recorded states."""
    stats=[]
    b,h,d=q.shape
    tiles=(k.size(2)+63)//64
    for s in range(op.parts):
        a=tiles*s//op.parts*64
        end=min(tiles*(s+1)//op.parts*64,k.size(2))
        u,z=op.o[:,:,s],op.z[:,:,s]
        if end==a:
            assert (u==0).all() and torch.isneginf(z).all()
            stats.append([a,end,None,None])
        else:
            y,l=reference(q,k[:,:,a:end],v[:,:,a:end])
            stats.append([a,end,diff(y,u),diff(l,z.double().reshape_as(l)*math.log(2))])
    p=op.z.double()*math.log(2)
    ref,_=reference(q,k,v)
    y=(op.o.double()*p.softmax(-1)[...,None]).sum(-2)
    rounded=y.bfloat16()
    wrong=(op.o.double()*op.z.double().softmax(-1)[...,None]).sum(-2)
    return dict(bounds=stats, from_states=diff(y,ref), after_cast=diff(rounded,ref),
                wrong_base=diff(wrong,ref), changed=int((rounded!=op.y).sum()),
                total=diff(op.y,ref))



def verify_replay(ops,graphs):
    summary={}
    for s,g in graphs.items():
        op=ops[s]
        op()
        tensors=[op.y] if op.parts==1 else [op.y,op.o,op.z]
        expected=[t.clone() for t in tensors]
        for t in tensors:
            t.fill_(torch.nan)
        g.replay()
        assert all(torch.equal(t,ref) for t,ref in zip(tensors,expected))
        summary[s]=[t.numel() for t in tensors]
    return summary


def check(b,n,source,is_test,model=None):
    q,k,v=source
    ref,_=reference(q,k,v)
    lib=lambda:sdpa(q[:,:,None,:],k,v,enable_gqa=True).squeeze(2)
    baseline=default(b,n)
    observed=launches(lib)
    assert len(observed)==(1 if baseline==1 else 2), observed
    if baseline!=1:
        assert observed[0]['grid']==[1,baseline,5*b],observed
    ops={str(s):Split(q,k,v,s) for s in choices(b,n)}
    assert not is_test or str(baseline) in ops
    assert max(op.bytes for op in ops.values())<=LIMIT
    errors={s:diff(op(),ref) for s,op in ops.items()}
    assert max(errors.values())<.04,errors
    graphs={s:graph(op) for s,op in ops.items()}
    # Outputs must be valid after replay too.
    verify_replay(ops,graphs)
    info=dict(b=b,n=n,baseline=baseline,lib=observed,lib_err=diff(lib(),ref),
              errors=errors,workspace={s:op.bytes for s,op in ops.items()})
    info['us']=sample(graphs,rounds=9)
    if not is_test:
        return info
    pick=str(decide(b,n,model)[0]) if model else str(baseline)
    best=min(info['us'],key=lambda s: statistics.median(info['us'][s]))
    info.update(pick=pick,winner=best)
    # Winner of search is fixed before this second, independent timing pass.
    selected=list(dict.fromkeys(['1',str(baseline),pick,best]))
    info['fresh']=sample({**{s:graphs[s] for s in selected},'torch':graph(lib)},rounds=17)
    info['actual']={s:launches(ops[s]) for s in selected}
    print(b,n,'predicted',pick,'search',best,'fresh',med(info['fresh']),flush=True)
    if model is None:
        info['actual']={s:launches(op) for s,op in ops.items()}
        info['pieces']={s:med(sample(dict(chunk=graph(op.first),merge=graph(op.last))))
                        for s,op in ops.items() if op.parts>1}
        info['local']=local(ops['5'],q,k,v)
        info['eager']=events({s:single(f) for s,f in {**ops,'torch':lib}.items()})
        for s,op in ops.items():
            assert info['actual'][s][0]['grid']==[5*b,int(s),1]
            assert op.parts==len(info['actual'][s])==1 or op.parts>1 and len(info['actual'][s])==2
    return info


def real(audit=False):
    import os
    sys.path.insert(0,os.environ['XFER'])
    from capture_dense import REV, Forward, Group, load, tokens, fill
    net=load(Path(os.environ['SMOL']))
    g=Group.allocate(net,tokens(0,8,2177))
    fill(net,g,2176,256)
    def snapshot(layer,q,k,v):
        ks,vs=g.store[layer].unbind()
        ks[:,:,2176].copy_(k)
        vs[:,:,2176].copy_(v)
        if layer==0:
            source=tuple(x[:7].clone().contiguous() for x in (q,ks,vs))
            if audit:
                ops={str(s):Split(*source,s) for s in choices(7,2177)}
                gs={s:graph(op) for s,op in ops.items()}
                summary=verify_replay(ops,gs)
                save('audit',revision=REV,elements=summary,vs_five={
                    s:int((op.y!=ops['5'].y).sum()) for s,op in ops.items()},
                    replay=launches(gs['5'].replay))
            else:
                result=check(7,2177,source,True)
                save('fixed',revision=REV,layer=0,case=result)
        return sdpa(q[:,:,None,:],ks,vs,enable_gqa=True).reshape(8,-1)
    Forward([(g,2176,2177)],paged=snapshot)(net)


@torch.inference_mode()
def main(mode):
    preflight(3500 if mode=='real' else 1600)
    assert torch.cuda.get_device_properties(0).multi_processor_count==24
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if mode=='real':
            return real('--audit' in sys.argv)
        assert mode in ('train','test')
        m=None
        if mode=='test':
            m=json.loads((ROOT/'frozen.json').read_text())
            assert m['predict']==[[b,n,*decide(b,n,m),default(b,n)] for b,n in TEST]
        results=[]
        for b,n in (TRAIN if mode=='train' else TEST):
            results.append(check(b,n,random(b,n),mode=='test',m))
        if m:
            # Caching costs. No device work, no queue. Include model and lookup separately.
            table={(b,n):decide(b,n,m)[0] for b,n in TEST}
            times={}
            for name,f in [('table',lambda b,n:table[b,n]), ('default',default),
                           ('model',lambda b,n:decide(b,n,m))]:
                t=time.perf_counter_ns()
                for _ in range(1000):
                    for b,n in TEST:
                        f(b,n)
                times[name]=(time.perf_counter_ns()-t)/1e3/(1000*len(TEST))
            m=dict(m,cpu_us=times)
        save(mode,cases=results,policy=m)


if __name__=='__main__':
    main(sys.argv[1])
