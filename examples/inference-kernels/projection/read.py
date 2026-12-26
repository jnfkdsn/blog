"""CPU companion. No PyTorch, CUDA, third-party model or network needed."""
from itertools import accumulate
from pathlib import Path
from statistics import median
from math import ceil, exp, log, fsum, isclose
import json, sys

def read(name):
    return json.loads((Path(__file__).parent/'results'/(name+'.json')).read_text())

def lanes():
    a,b,c=[],[],[]
    for lane in range(32):
        g,t=divmod(lane,4)
        a.extend((g+i,2*t+j+d) for j in (0,8) for i in (0,8) for d in range(2))
        b.extend((2*t+j+d,g) for j in (0,8) for d in range(2))
        c.extend((g+i,2*t+d) for i in (0,8) for d in range(2))
    assert a[13*8:14*8:2]==[(3,2),(11,2),(3,10),(11,10)]
    for x,rows,cols in [(a,16,16),(b,16,8),(c,16,8)]:
        assert len(set(x))==len(x)==rows*cols
        assert all(0<=r<rows and 0<=s<cols for r,s in x)
    print('fragment A, B, accumulator',len(a),len(b),len(c))

def stores():
    # 64-wide FP32 row, aligned. One warp covers two rows of threads.
    # Model instruction granularity explicitly. No cache hit assumption.
    for layout in ('spaced','packed','packed-vector'):
        def col(u,j):
            return u+16*j if layout=='spaced' else 4*u+j
        cover={(v+16*i,col(u,j)) for u in range(16) for v in range(16)
               for i in range(4) for j in range(4)}
        assert len(cover)==4096
        width=4 if layout.endswith('vector') else 1
        requests=0
        for i in range(4):
            for j in range(0,4,width):
                requests+=len({((l//16+16*i)*64+col(l%16,j+d))//8
                              for l in range(32) for d in range(width)})
        print(layout,'store sectors per warp',requests)
        assert requests==(256 if layout=='packed' else 64)

def partition(tiles,steps,p):
    total=tiles*steps
    assert 1<=p<=total
    slots={}
    for w in range(p):
        start=w*total//p
        end=(w+1)*total//p
        while start<end:
            tile=start//steps
            stop=min((tile+1)*steps,end)
            assert tile+w not in slots
            slots[tile+w]=(tile,start,stop)
            start=stop
    def owner(i):
        return ((i+1)*p-1)//total
    for t in range(tiles):
        j=t*steps
        for w in range(owner(j),owner(j+steps-1)+1):
            tile,start,end=slots[t+w]
            assert t==tile and j==start
            j=end
        assert j==(t+1)*steps
    assert len(slots)<=tiles+p-1
    return slots

def cdf(weights,u):
    target=u*fsum(weights)
    left=0.
    for idx,right in enumerate(accumulate(weights)):
        if target<right:
            return idx,(target-left)/weights[idx]
        left=right
    raise ValueError('invalid draw or loss of precision')

def sample():
    # Positive finite example. Canonical order is ascending vocabulary ID.
    z=[1001.,997.,1001.,999.,998.,1001.,1000.]
    order=lambda i:(-z[i],i)
    for width in range(1,len(z)+1):
        parts=[range(i,min(i+width,len(z))) for i in range(0,len(z),width)]
        local=[max(z[i] for i in b) for b in parts]
        weights=[[exp(z[i]-m) for i in b] for m,b in zip(local,parts)]
        peak=max(local)
        mass=[exp(m-peak)*fsum(s) for m,s in zip(local,weights)]
        gold=[exp(v-peak) for v in z]
        assert isclose(log(fsum(mass)),log(fsum(gold)))
        top=[i for b in parts for i in sorted(b,key=order)[:2]]
        assert sorted(top,key=order)[:2]==[0,2]
        if width==5:
            u=fsum(gold[:5])/fsum(gold)
            b,v=cdf(mass,u)
            print('boundary',u,'direct',cdf(gold,u)[0],'grouped',parts[b][cdf(weights[b],v)[0]])
        for t in range(1000):
            u=(t+.5)/1000
            b,v=cdf(mass,u)
            assert parts[b][cdf(weights[b],v)[0]]==cdf(gold,u)[0]
    print('ties, log normalizer, 7 partitions x 1000 ordered draws OK')

def check():
    for a in range(1,10):
        for b in range(1,13):
            for p in range(1,a*b+1):
                partition(a,b,p)
    lanes()
    stores()
    sample()
    counters=read('counters')['results']
    for key in ['dot','block','plain','pad']:
        assert counters['scalar-'+key]['smsp__sass_thread_inst_executed_op_ffma_pred_on.sum']==128*512*512
    for key,(m,n,k) in [('one',(128,512,512)),('two',(128,512,512)),('edge',(35,37,40))]:
        issued=counters[key]['sm__inst_executed_pipe_tensor.sum']/32
        assert issued==ceil(m/32)*ceil(n/32)*8*ceil(k/16)
        print(key,'HMMA',int(issued),'useful',round(m*n*k/(issued*2048),5))
    for r in read('multiply')['partitions']:
        m,n,k=r['shape']
        tiles=ceil(m/32)*ceil(n/32)
        for p in (73,144):
            slots=partition(tiles,ceil(k/16),p)
            assert r['bytes']['stream-'+str(p)]==4096*(tiles+p-1)
            print(r['shape'],p,'slots used/reserved',len(slots),tiles+p-1)
    for trial in [1,2]:
        for case in read('pair'+str(trial))['runs']:
            diffs=[]
            for group in case['groups']:
                means=group['means']
                d=sum(v*(1 if t=='A' else -1) for t,v in zip(group['order'],means))/2
                assert abs(d-group['a_minus_b'])<1e-6
                diffs.append(d)
            print('A-B us',trial,case['count'],round(median(diffs),2),'positive',sum(d>0 for d in diffs))
    for r in read('choices')['runs']:
        x={key:median(v) for key,v in r['samples_us'].items()}
        print('M',r['m'],'lt0.0 lt4.0 g1 g8 us',*(round(x[k],2) for k in ('lt0.0','lt4.0','g1','g8')))
    h=read('history')['comparison']
    assert h['next_abs']<h['duplicate_slot_abs'] and len(set(h['slots']))==18
    z=read('vocab')['result']
    assert all(abs(a-b)<1e-11 for a,b in zip(z['fixed'],z['ref']))
    probe=z['diagnostic']
    assert probe['equal_summaries'] and probe['different']==[0,0] and probe['top']==z['top']
    print(z)

if __name__=='__main__':
    if len(sys.argv)==1:
        for r in read('layer')['device']:
            print(r['id'],r['us'],r['external_id'],r['correlation'],r['op'],r['dims'] if r['op']=='aten::mm' else '',r['name'].split('<')[0][:48])
    elif sys.argv[1]=='check':
        check()
    else:
        for i,s,e in partition(*map(int,sys.argv[1:])).values():
            print('tile',i,'jobs',s,e)
