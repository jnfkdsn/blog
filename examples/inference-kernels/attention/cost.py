"""Same calling boundary including selection. No new fitting or candidate search."""
from sweep import random,Split,reference,preflight,save,TEST,ROOT,torch,json,diff
from policy import decide,default,integer
import sys
from pathlib import Path
from measure import wall,med
import random as rng


@torch.inference_mode()
def main(add_integer):
    preflight(1600)
    # The integer rule is derived for one frozen model, never for a local refit.
    src=Path(__file__).parent/'results' if add_integer else ROOT
    frozen=json.loads((src/'frozen.json').read_text())
    results=[]
    order=rng.Random(21)
    for b,n in TEST:
        q,k,v=random(b,n)
        key=(b,n)
        memo={key:decide(b,n,frozen)[0]}
        base=default(b,n)
        ops={s:Split(q,k,v,s) for s in {base,memo[key]}}
        y,_=reference(q,k,v)
        for op in ops.values():
            assert diff(op(),y)<.04
        # Same source of dimensions, same mode of invocation, preallocated outputs.
        def loop(policy):
            for _ in range(32):
                shape=(q.shape[0],k.shape[2])
                ops[policy(shape)]()
        rules={'library_rule':lambda x:default(*x),'cached':memo.__getitem__,
               'online':lambda x:decide(*x,frozen)[0]}
        if add_integer:
            assert integer(b,n)==memo[key]
            rules['integer']=lambda x:integer(*x)
        for f in rules.values():
            loop(f)
        t={key:[] for key in rules}
        names=list(t)
        for _ in range(13):
            order.shuffle(names)
            for name in names:
                t[name].append(round(wall(lambda:loop(rules[name]),1)[0]/32,4))
        print(key,med(t),flush=True)
        results.append(dict(b=b,n=n,median=med(t),wall=t))
    save('dispatch' if add_integer else 'cost',cases=results)


if __name__=='__main__':
    main('--integer' in sys.argv)
