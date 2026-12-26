"""Scalar derivations and saved device measurements, standard library only."""
from math import exp,log,inf,fsum,isclose,ceil
from statistics import median
from pathlib import Path
import json,random,sys
from policy import default,decide,TEST,choices

def load(name):
    return json.loads((Path(__file__).parent/'results'/(name+'.json')).read_text())


def merge(a,b):
    if a is None or b is None:
        return b if a is None else a
    m=max(a[0],b[0])
    x,y=exp(a[0]-m),exp(b[0]-m)
    return m,x*a[1]+y*b[1],[x*u+y*v for u,v in zip(a[2],b[2],strict=True)]


def fold(scores,values):
    state=None
    for s,v in zip(scores,values,strict=True):
        if s!=-inf:
            state=merge(state,(s,1.,v))
    return state


def finish(a,d):
    if a is None:
        return -inf,[0.]*d
    m,l,u=a
    return m+log(l),[x/l for x in u]


def attention(q,k,v,visible,chunk):
    d=len(q)
    state=None
    for start in range(0,len(k),chunk):
        idx=[j for j in range(start,min(start+chunk,len(k))) if visible(j)]
        scores=[fsum(a*b for a,b in zip(q,k[j],strict=True))/d**.5 for j in idx]
        state=merge(state,fold(scores,[v[j] for j in idx]))
    return finish(state,len(v[0]))


def scalar():
    a,b=fold([0,0],[[1,0],[3,2]]),fold([log(4)],[[5,-2]])
    print('m,den,num:',a,b,merge(a,b))
    z,r=finish(merge(a,b),2)
    assert isclose(r[0],4.) and isclose(r[1],-1.) and isclose(z,log(6))
    print('ln Z, output:',z,r)
    assert finish(fold([-inf],[[1]]),1)==(-inf,[0.])
    rng=random.Random(15)
    q=[.25,-.75]
    for n in [1,9,129]:
        k=[[rng.uniform(-2000,2000),rng.random()] for _ in range(n)]
        v=[[rng.uniform(-1,1) for _ in range(3)] for _ in range(n)]
        for length in [0,1,(n+1)//2,n]:
            s=[sum(a*b for a,b in zip(q,x))/2**.5 for x in k[:length]]
            m=max(s,default=-inf)
            w=[exp(i-m) for i in s]
            out=[fsum(wi*x[i] for wi,x in zip(w,v))/sum(w) if w else 0 for i in range(3)]
            for chunk in (1,5,64):
                l,y=attention(q,k,v,lambda j:j<length,chunk)
                assert isclose(l,m+log(sum(w)) if w else -inf,abs_tol=1e-10)
                assert all(isclose(a,b,abs_tol=1e-12) for a,b in zip(y,out))
    print('masked / empty rows, extreme scores and last partial tile OK')


def dispatch():
    f=load('frozen')
    training=load('train')['cases']
    assert not set(TEST)&{(x['b'],x['n']) for x in training}
    report=[]
    for a,b in zip(load('test')['cases'],load('cost')['cases'],strict=True):
        key=a['b'],a['n']
        assert key==(b['b'],b['n'])
        s,estimate=decide(*key,f)
        base=default(*key)
        assert str(s)==a['pick'] and base==a['baseline']
        assert sorted(map(int,a['us']))==choices(*key)
        win=min(a['us'],key=lambda x:median(a['us'][x]))
        assert win==a['winner']
        t={x:median(values) for x,values in a['fresh'].items()}
        pred=t[str(s)]
        print(*key,'rule/pick/search',base,s,win,'us',*[round(i,3) for i in
              (t[str(base)],pred,t[win],t['torch'])],'vs rule / vs search / prediction error (%)',
              *[round((r-1)*100,2) for r in (pred/t[str(base)],pred/t[win],estimate/pred)])
        report.append((pred/t[str(base)],pred/t[win],abs(estimate/pred-1)))
    for times in [[x['fresh'] for x in load('test')['cases']],
                  [x['us'] for x in load('repeat')['cases']]]:
        print('six-call estimate (us):',*[round(sum(median(t[str(r[k])]) for r,t in
            zip(load('test')['cases'],times,strict=True)),3) for k in ('baseline','pick')])
    print('mean time ratio, mean search ratio, mean absolute relative error',
          [sum(v)/len(v) for v in zip(*report)])


def partition(first,second,pages):
    """FlashInfer 0.5.2, SM89, FA2 non-graph, 16/8 heads, fixed positive page count."""
    if not (1<=first<=1025 and 1<=second<=3073 and pages>0):
        raise ValueError("Need positive new rows within each history, and a positive segment size")
    parts=[ceil(n/pages) for n in [65,193]]
    avg=(2*first+2*second)//2
    height=128 if avg>64 else 64 if avg>16 else 16
    tasks=sum(ceil(2*r/height)*count for r,count in zip((first,second),parts))
    ptr=[0]
    for r,count in zip((first,second),parts):
        for _ in range(r):
            ptr.append(ptr[-1]+count)
    pairs=sum(r*n-r*(r-1)//2 for r,n in zip([first,second],[1025,3073]))
    return tasks,ptr,pairs


def block_counts(order,width):
    # Forward scatter from logical pairs; no inverse page lookup or PyTorch.
    perm=load('order') if order=='scatter' else list(range(257))
    assert sorted(perm)==list(range(257))
    counts=[[0]*33 for _ in range(3)]
    for row in range(384):
        pos=row+(897 if row<128 else 2689)
        for j in [*range(16),*range(pos-width+1,pos+1)]:
            assert 0<=j<=pos and pos-width+1>=16
            page=j//16
            label=page if row<128 or not page else 64+page
            counts[row//128][perm[label]//8]+=1
    return counts


def audit_artifacts():
    folder=Path(__file__).parent/'results'
    for m,cfg in load('compilation')['prefill'].items():
        ir=(folder/cfg['ttgir']).read_text()
        layout=next(s for s in ir.splitlines() if s.startswith('#mma = '))
        sass=(folder/cfg['sass']).read_text()
        hmma=sass.count("HMMA.16816.F32.BF16")
        bars=sass.count("BAR.SYNC.DEFER")
        assert hmma==cfg['static_hmma'] and bars==cfg['static_bar_sync_defer']
        assert hmma*cfg['warps']==2*int(m)*64*64//2048
        print(m,layout,'HMMA',hmma,'BAR',bars)
    print('CPU us',{k:round(median(v),4) for k,v in load('selector_cpu')['us'].items()})
    for tag in ('dispatch','dispatch_repeat'):
        for row in load(tag)['cases']:
            ts=row['wall']
            delta=[o-i for o,i in zip(ts['online'],ts['integer'],strict=True)]
            print(tag,(row['b'],row['n']),{k:round(median(v),3) for k,v in ts.items()},
                  'paired savings us',round(median(delta),3),'wins',sum(d>0 for d in delta))


def check():
    audit_artifacts()
    scalar()
    counts=load('observe')
    for key,n in [('skip',1088),('full',2048)]:
        assert counts[key]['sm__inst_executed_pipe_tensor.sum']==16*n*4*64
    for a in load('forward')['tests']:
        assert a['True']['error']<.03 and a['True']['tiles']<=a['False']['tiles']
    r=load('fixed')['case']
    assert len(r['actual'])==16 and not r['workspace']['1']
    for s in range(2,17):
        assert r['workspace'][str(s)]==4*7*15*s*65
        assert r['actual'][str(s)][0]['grid']==[35,s,1]
    audit=load("audit")
    assert len(audit["elements"])==16 and [k["grid"] for k in audit["replay"]]==[[35,5,1],[105,1,1]]*12
    print("different vs 5",audit["vs_five"])
    dispatch()
    p=load('plan')
    for name,rows,width in [('auto',(1,3),49),('changed',(3,1),49),('trial',(1,3),16)]:
        t,m,n=partition(*rows,width)
        print(rows,width,t,m,n)
        plan=p['tests'][name]['plan']
        assert (t,m,width)==(plan['tasks'],plan['merge'],plan['width'])
    wide=load('blocks')['test']['plan']
    tasks,ptr,pairs=partition(9,1,49)
    assert tasks==8==wide['tasks'] and ptr==wide['merge'] and ptr[-1]==22
    for name in ['pages','qwen_pages']:
        a=load(name)
        assert a['wrong_group']>.05 and a['next']['correct']<a['next']['cross']
    for which in ['linear','scatter','narrow']:
        val=load('flex')[which]
        assert val['matrix']==block_counts(val['order'],val['width'])
        profile=load('flex_counts')
        counters=profile['samples'][which]
        cells=sum(x>0 for row in val['matrix'] for x in row)
        tiles=cells*(128//32)*(128//64)*16
        expected=tiles*2*32*64*128//2048*profile['calls']
        assert counters['sm__ctas_launched.sum']==profile['calls']*12*16
        assert counters['sm__inst_executed_pipe_tensor.sum']==expected
        lists=4*16*sum(n>0 for counts in (val['counts']['partial'],val['counts']['full']) for n in counts)
        sectors=49152+1024*tiles+64*tiles+32*192+8*tiles+8*(tiles-2*lists)
        assert counters['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum']==profile['calls']*sectors
        print(which,'nonempty',cells,'tiles per call',tiles,'tensor total',expected,'load sectors/call',sectors)
        us=val['samples']
        for layers in [2,7,28]:
            deltas=[layers*(a-b)-c for a,b,c in zip(us['score'],us['sparse'],us['index'],strict=True)]
            print(which,layers,'estimated wins',sum(x>0 for x in deltas),'median saved us',round(median(deltas),2))
        assert sum(map(sum,val['matrix']))==val['pairs']==384*(val['width']+16)
        for key,fn in [('full',lambda x:x==16384),('partial',lambda x:0<x<16384)]:
            assert val['counts'][key]==[sum(map(fn,row)) for row in val['matrix']]
    print('32 layers changed counts',sum(x['regroup']>0 for x in load('smol')['layers']))
    print('Qwen3 forward median us',load('bridge')['median'])


if __name__=='__main__':
    if len(sys.argv)==1:
        check()
    elif len(sys.argv)==4:
        print('tasks, merge offsets, pairs:',partition(*map(int,sys.argv[1:])))
    else:
        print('usage: python read.py [A_rows B_rows pages_per_chunk]')
