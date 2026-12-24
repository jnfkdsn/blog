"""Finite conditional sampling, with probabilities before any masks."""
from pathlib import Path
from fractions import Fraction as F
from math import exp, fsum, isclose
import json
import sys
from vocabulary import CHECKPOINT, documents, allowed, compile_tokens, validate


def audit_fields(field):
    trials=field['trials']
    subset=json.loads(CHECKPOINT.read_text())
    vocab={int(k):bytes.fromhex(v) for k,v in subset['pieces'].items()}
    eos=subset['eos']
    m=compile_tokens(list(documents()),vocab)
    for t in [*trials,field['forced']]:
        forced=t is field['forced']
        data=b''
        q=0
        assert len(t['trace'])==len(t['history'])==len(t['scores'])
        for step,(state,left,ids,choice,_) in enumerate(t['trace']):
            assert q==state and left==t['limit']-step
            assert ids==sorted(allowed(m,q,left,eos))
            assert choice==t['history'][step] and choice in ids
            scores=t['scores'][step]
            assert len(scores)==len(ids)
            if forced and step==2:
                assert choice==3252
            else:
                assert choice==ids[scores.index(max(scores))]
            if choice==eos:
                assert step==len(t['history'])-1
                validate(data)
            else:
                data+=vocab[choice]
                q=m[0][q][choice]
        if not t['trace']:
            assert not allowed(m,q,t['limit'],eos)
        else:
            assert t['history'][-1]==eos
        assert t['text']==data.decode()
        print('forced' if forced else 'limit',t['limit'],'used',len(t['history']),t['text'] or 'no feasible path')


def conditional(rows, eos):
    # Missing edges go straight to failure. The same spelling can have
    # several histories, each with a different next-token law.
    h={}
    def solve(s):
        if s and s[-1]==eos:
            h[s]=1.
        else:
            h[s]=fsum(p*solve(s+(x,)) for x,p in rows[s].items())
        return h[s]
    if solve(())==0:
        raise ValueError('zero probability of success')
    leaves={}
    def walk(s,raw,local,target):
        if s and s[-1]==eos:
            assert isclose(target,raw/h[()],rel_tol=1e-12)
            leaves[s]=(raw,local,target)
            return
        z=fsum(rows[s].values())
        for x,p in rows[s].items():
            child=s+(x,)
            if h[child] and p:
                walk(child,raw*p,local*(p/z),target*(p*h[child]/h[s]))
            else:
                # Here the local comparison assumes no reachable dead ends.
                raise ValueError('local path to failure or zero-probability edge')
    walk((),1.,1.,1.)
    assert set(rows)=={s for s in h if not s or s[-1]!=eos}
    for i,total in enumerate([h[()],1.,1.]):
        assert isclose(fsum(v[i] for v in leaves.values()),total,rel_tol=1e-12)
    return leaves,h


def run(path):
    masses=list(map(lambda x:F(x,8),[1,3,3,1]))
    legal=masses[::2]
    rows={():{'A':sum(masses[:2]),'B':sum(masses[2:])},
          ('A',):{0:F(1,4)},('B',):{0:F(3,4)}}
    leaves,h=conditional(rows,0)
    assert h[()]==sum(legal)
    for i,key in enumerate(leaves):
        assert leaves[key]==(legal[i],F(1,2),legal[i]/sum(legal))
    print('two steps',leaves)
    try:
        conditional({():{}},0)
    except ValueError as exc:
        print(exc)
    else:
        raise AssertionError

    record=json.loads(path.read_text())
    audit_fields(record['field'])
    w=record['words']
    table={tuple(row['prefix']):{x:exp(lp) for x,lp in zip(row['allowed'],row['logp'])}
           for row in w['rows']}
    words={(13048,):'Hi',(47978,):'Ho',(39,72):'Hi',(39,78):'Ho'}
    paths,h=conditional(table,w['eos'])
    assert {s[:-1] for s in paths}==set(words)
    print('success',h[()],'expected attempts',1/h[()])
    print('path | p(EOS) | raw joint | local | conditional')
    for s,values in paths.items():
        print(s[:-1],*(f'{v:.9g}' for v in (h[s[:-1]],*values)))
    for word in ('Hi','Ho'):
        print(word,*(fsum(v[i] for s,v in paths.items() if words[s[:-1]]==word)
                     for i in [1,2]))
    print('path TV',fsum(abs(l-c) for _,l,c in paths.values())/2)
    # A different protocol: stop as soon as the two bytes are complete.
    # Neither word is a proper prefix of the other.
    early={s:v[0]/h[s[:-1]] for s,v in paths.items()}
    print('without EOS',fsum(early.values()),'Hi conditional',
          fsum(v for s,v in early.items() if words[s[:-1]]=='Hi')/fsum(early.values()))


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else CHECKPOINT.with_name('model.json'))
