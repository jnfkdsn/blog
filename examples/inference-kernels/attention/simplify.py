"""Compare choices, not GPU speed. No third-party packages required."""
import json
from pathlib import Path
import platform
import random
from statistics import median
import sys
import time
from policy import TRAIN, TEST, decide, default, integer, ROOT


def check():
    model=json.loads((Path(__file__).parent/'results/frozen.json').read_text())
    _,wave,a,_,b,states,_=model['coef']
    assert model['capacity']==96 and wave==states==0 and 0<b<a
    known=set(TRAIN+TEST)
    rng=random.Random(208)
    # Disjoint points, with additional probes at divisibility and capacity boundaries.
    new=[(batch,n) for batch in range(1,16)
         for n in rng.sample([x for x in range(1,16385) if (batch,x) not in known],1469)]
    edge=[(batch,64*k+d) for batch in (1,5,8,9,12,16,67,68,135)
          for k in (1,2,7,8,15,16,17,31,32,33,255) for d in (-1,0,1)]
    for name,pairs in [('train',TRAIN),('test',TEST),('new',new),('edge',edge)]:
        for pair in pairs:
            assert integer(*pair)==decide(*pair,model)[0],pair
        print(name,len(pairs),'identical choices')
    # The first test shape has a genuine tie, and the smaller s must win.
    assert integer(2,1473)==8
    return model


def measure(model):
    memo={x:decide(*x,model)[0] for x in TEST}
    functions={'online':lambda x:decide(*x,model)[0],
               'library_rule':lambda x:default(*x),'integer':lambda x:integer(*x),
               'cached':memo.__getitem__}
    rng=random.Random(202)
    us={n:[] for n in functions}
    names=list(us)
    pairs=TEST*1000
    for f in functions.values():
        for key in pairs[:60]:
            f(key)
    for _ in range(11):
        rng.shuffle(names)
        for name in names:
            f=functions[name]
            start=time.perf_counter_ns()
            for key in pairs:
                f(key)
            us[name].append((time.perf_counter_ns()-start)/1000/len(pairs))
    print({k:median(v) for k,v in us.items()})
    ROOT.mkdir(exist_ok=True)
    (ROOT/'selector_cpu.json').write_text(json.dumps(dict(python=platform.python_version(),
        calls=len(pairs),us=us),indent=2)+'\n')


if __name__=='__main__':
    model=check()
    if '--time' in sys.argv:
        measure(model)
