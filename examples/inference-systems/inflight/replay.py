"""Independent streams, a fixed CDF, and the stored device trace. Standard library."""
import json
import math
from random import Random
from pathlib import Path

def assign(order, shared):
    r = Random(1)
    states = {'A':r, 'B':r if shared else Random(2)}
    out = {'A':[], 'B':[]}
    for k in order:
        u = states[k].random()
        out[k].append((round(u,4),int(u >= .5)))
    return out


def compare():
    for shared in [True,False]:
        left, right = (assign(order,shared) for order in ['ABAB','BABA'])
        print('global' if shared else 'local', left, right)
        assert (left != right) == shared
    d = json.loads((Path(__file__).parents[1]/'results/inflight/device.json').read_text())
    assert d['exchange']['answer'][::-1] == d['exchange']['input']
    for r in d['reuse']:
        print(r['path'],*[round(r[k]['tv'],6) for k in ('at_read','drained')],r['new_kv'])
    for k,v in d['batch']['runs'].items():
        print(k,v['changed'],round(v['tv'],7),v['top'])
    x = d['batch']['split']
    if x:
        assert [i<=x['i'] for i in x['choices']] == [x['u']<c for c in x['cdf']]
        assert x['u'] == sum(x['cdf'])/2
        for token,(reported,lo,hi) in zip(x['choices'],x['intervals'],strict=True):
            assert token == reported and 0 <= lo <= x['u'] < hi <= 1+1e-12
        print('threshold',x['i'],x['u'],x['choices'])
        print("selected intervals",x["intervals"])
        print("fixed/free",x['fixed']['tv'],x['free']['tv'])
        print('probability ratios',*[math.exp(x['logp'][j]-x['logp'][0]) for j in (1,2)])
    # Total variation and disagreement with common uniforms need not agree.
    p,q = [2,4,4],[3,4,3]
    def draw(nums):
        return [i for i,n in enumerate(nums) for _ in range(n)]
    print("TV",sum(abs(a-b) for a,b in zip(p,q))/20,
          "disagree",sum(a!=b for a,b in zip(draw(p),draw(q)))/10)


if __name__=='__main__':
    compare()
