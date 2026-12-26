"""A deliberately small model for BF16, 15 / 5 heads, d=64, ONE 24-SM device."""
import json, math, sys, time
from pathlib import Path
from statistics import median

TRAIN = [(b,n) for n in (769,2177,6144,12288) for b in (1,4,7,10)]
TEST = [(2,1473),(3,3585),(6,4609),(9,8193),(12,3073),(2,10241)]
LIMIT = 512*1024
ROOT = Path(__file__).resolve().parents[1]/'runs'


def default(b,n):
    tiles,blocks=b*5, math.ceil(n/256)
    if tiles>=48*.8:
        return 1
    scores={}
    for s in range(1,min(blocks,48)+1):
        if s==1 or math.ceil(blocks/s)!=math.ceil(blocks/(s-1)):
            waves=tiles*s/48
            scores[s]=waves/math.ceil(waves)
    return min(s for s in scores if scores[s]>=.85*max(scores.values()))


def choices(b,n):
    return [s for s in range(1,17) if s==1 or s*b*15*65*4<=LIMIT]


def features(b,n,s,c):
    waves=math.ceil(b*5*s/c)
    return (1, waves, waves*math.ceil(n/(64*s)), b*5*math.ceil(n/64)/c,
            int(s>1), 0 if s==1 else b*15*s/1024,
            b*n/1024 if 1280*b*n > 32*2**20 else 0)


def integer(b,n):
    """Ordering only, for results/frozen.json. Do not reuse for another fit."""
    blocks = (n+63)//64
    best = (5*b+95)//96 * blocks
    pick = 1
    stop = min(16, LIMIT//(b*15*65*4))
    for s in range(2,stop+1):
        cost = ((5*b*s+95)//96) * ((blocks+s-1)//s)
        if cost < best:
            best,pick = cost,s
    return pick


def fit(records):
    import numpy as np
    rows=[(r['b'],r['n'],int(s),median(ts)) for r in records for s,ts in r['us'].items()]
    # Nonnegative least squares with a tiny feature set. Enumerate active columns.
    y=np.array([t for *_,t in rows])
    best=float('inf')
    for c in range(24,265,24):
        x=np.array([features(b,n,s,c) for b,n,s,_ in rows])
        for mask in range(1,1<<7):
            sel=[i for i in range(7) if mask>>i&1]
            w=np.zeros(7)
            w[sel]=np.linalg.lstsq(x[:,sel]/y[:,None],np.ones_like(y),rcond=None)[0]
            resid=np.mean((x@w/y-1)**2)
            if min(w)>=0 and resid<best:
                best=resid
                model={'capacity':c,'coef':w.tolist(),'train_rms':float(best**.5)}
    return model


def decide(b,n,model):
    times={s:sum(x*w for x,w in zip(features(b,n,s,model['capacity']),model['coef']))
           for s in choices(b,n)}
    s=min(times,key=times.get)
    return s,times[s]


if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'train.json'
    m=fit(json.loads(path.read_text())['cases'])
    m['predict']=[[b,n,*decide(b,n,m),default(b,n)] for b,n in TEST]
    print(json.dumps(m,indent=2))
    if '--freeze' in sys.argv:
        (ROOT/'frozen.json').write_text(json.dumps(m,indent=2)+'\n')
