"""Chapters 30 and 32. Compare probability mass before and after top-p."""
import json
from math import exp, fsum, isclose, isfinite, log
from pathlib import Path
import sys
from sampling import select

ROOT=Path(__file__).resolve().parents[1]/'results/inflight'


def tv(p,q):
    return fsum(abs(p.get(i,0)-q.get(i,0)) for i in p.keys() | q.keys())/2


def disagree(p,q):
    """Same uniform random variable, both CDFs in token ID order."""
    a=b=0.
    same=[]
    for i in sorted(p.keys() | q.keys()):
        left=max(a,b)
        a+=p.get(i,0)
        b+=q.get(i,0)
        same.append(max(0,min(a,b)-left))
    assert abs(a-1)<1e-11 and abs(b-1)<1e-11
    return 1-fsum(same)


def distribution(z,p):
    return select(z,range(len(z)),1.,len(z),p)


def tiny():
    z=[log(6),log(3),0.]
    pair=[[z[0]+d,*z[1:]] for d in (1e-6,-1e-6)]
    for threshold in [1.,.9]:
        a,b=[distribution(x,threshold) for x in pair]
        print('tiny',threshold,*(tuple(round(t.get(i,0.),10) for i in range(3)) for t in (a,b)))
        print('TV',round(tv(a,b),10))
    assert len(a)==2 and len(b)==3 and tv(a,b)>.1


def vectors(data):
    values=data['values']
    assert all(map(isfinite,values))
    result=[]
    for key in ('solo','eight'):
        idx=[i for block in data[key] for i in block]
        assert len(idx)==151936 and min(idx)>=0 and max(idx)<len(values)
        result.append([values[i] for i in idx])
    return result


def device(path,summary):
    data=json.loads(path.read_text())
    run=json.loads(summary.read_text())
    assert data['inputs']==run['inputs']
    z=vectors(data)
    p,q=[distribution(x,1.) for x in z]
    # These checks tie this second measurement to the comparison in Chapter 30.
    split=run['batch']['split']
    base=run['batch']['runs']['eight']
    assert isclose(tv(p,q),base['tv'],abs_tol=1e-12,rel_tol=0)
    assert [next(iter(d)) for d in (p,q)]==base['top']
    if split:
        sampled=split['choices'][0]  # both logp entries refer to the solo draw
        for dist,lp,(i,lo,hi) in zip([p,q],split['logp'][:2],split['intervals'],strict=True):
            assert abs(dist[sampled]-exp(lp))<1e-12 and abs(dist[i]-(hi-lo))<1e-12
            assert abs(fsum(v for j,v in dist.items() if j<i)-lo)<1e-12
    print('full TV',round(tv(p,q),10),'common-u disagreement',round(disagree(p,q),10))
    for name,d in [('solo',p),('eight',q)]:
        print(name,'first two',[(i,round(d[i],10)) for i in list(d)[:2]])
    # What can we prove with just the earlier trace? The runner-up has at
    # least as much mass as any one other known token.
    bound=None
    if split and split['choices'][0]==base['top'][0]==base['top'][1]:
        top=exp(split['logp'][1])
        _,lo,hi=split['intervals'][1]
        if top<.896<=exp(split['logp'][0]):
            bound=(hi-lo)/(top+hi-lo)
            print('old lower bound',round(bound,10))
    if bound is None:
        print('the original threshold argument does not apply to this run')
    print('raw top scores',[(i,z[0][i],z[1][i]) for i in list(p)[:2]])
    for alpha in (.89,.896,.90):
        a,b=[distribution(x,alpha) for x in z]
        print('top-p',alpha,'sizes',len(a),len(b),'TV',round(tv(a,b),10),
              'common-u disagreement',round(disagree(a,b),10))
        if alpha==.896 and bound is not None:
            assert len(a)==1 and tv(a,b)+1e-12>=bound
            print('eight kept',[(i,round(v,10)) for i,v in b.items()],
                  'TV ratio',round(tv(a,b)/tv(p,q),6))


if __name__=='__main__':
    tiny()
    if len(sys.argv) not in (1,3):
        raise SystemExit('usage: sensitivity.py [scores.json device.json]')
    device(*(map(Path,sys.argv[1:]) if len(sys.argv)==3 else (ROOT/'scores.json',ROOT/'device.json')))
