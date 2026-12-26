"""A second process. Both the trained policy and the empirical challenger stay fixed."""
from sweep import *
from policy import ROOT


@torch.inference_mode()
def main():
    preflight(1600)
    data=Path(__file__).parent/'results'
    model=json.loads((data/'frozen.json').read_text())
    results=[]
    for row in json.loads((data/'test.json').read_text())['cases']:
        b,n=row['b'],row['n']
        q,k,v=random(b,n)
        ref,_=reference(q,k,v)
        assert row['pick']==str(decide(b,n,model)[0])
        opts=list(dict.fromkeys([str(default(b,n)),row['pick'],row['winner']]))
        ops={s:Split(q,k,v,int(s)) for s in opts}
        for s,op in ops.items():
            assert diff(op(),ref)==row['errors'][s]
        gs={s:graph(op) for s,op in ops.items()}
        us=sample(gs,rounds=31)
        print(b,n,med(us))
        results.append(dict(b=b,n=n,us=us))
    save('repeat',cases=results)


if __name__=='__main__':
    main()
