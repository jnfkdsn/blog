"""Leave out one whole training shape at a time. Requires NumPy, no GPU."""
import json
from pathlib import Path
from policy import fit, decide, integer, choices, TEST, ROOT


def main():
    cases=json.loads((Path(__file__).parent/'results/train.json').read_text())['cases']
    assert len(cases)==len({(r['b'],r['n']) for r in cases})==16
    folds=[]
    for i,r in enumerate(cases):
        model=fit(cases[:i]+cases[i+1:])
        a,b=model['coef'][2],model['coef'][4]
        pair=(r['b'],r['n'])
        small=decide(2,65,model)[0]
        picks=[decide(*shape,model)[0] for shape in TEST]
        print(pair,model['capacity'],round(a,6),round(b,6),small,picks)
        folds.append(dict(removed=pair,model=model,small=small,picks=picks))
    print('second launch more expensive:',sum(f['model']['coef'][4]>f['model']['coef'][2] for f in folds))
    for B,L in TEST:
        def work(s):
            return ((5*B*s+95)//96)*((L+64*s-1)//(64*s))
        gap=work(1)-min(map(work,choices(B,L)))
        print('gap vs single',(B,L),gap)
    print('frozen small',integer(2,65),'frozen test',[integer(*shape) for shape in TEST])
    ROOT.mkdir(exist_ok=True)
    (ROOT/'sensitivity.json').write_text(json.dumps(folds,indent=2)+'\n')


if __name__=='__main__':
    main()
