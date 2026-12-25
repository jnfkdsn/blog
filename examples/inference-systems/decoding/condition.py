"""Finite conditional sampling, with probabilities before any masks."""
from pathlib import Path
from fractions import Fraction as F
from math import exp, fsum, isclose, isfinite
import json
import sys
from vocabulary import CHECKPOINT, documents, allowed, compile_tokens, validate


def audit_fields(field):
    """Check this fixed five-budget experiment and its one controlled intervention."""
    trials=field['trials']
    assert sorted(t['limit'] for t in trials)==[9,10,13,14,20], 'missing or duplicate budget'
    by_limit={t['limit']:t for t in trials}
    altered=field['forced']
    assert altered['limit']==13 and all(t is not altered for t in trials)
    subset=json.loads(CHECKPOINT.read_text())
    vocab={int(k):bytes.fromhex(v) for k,v in subset['pieces'].items()}
    eos=subset['eos']
    m=compile_tokens(list(documents()),vocab)
    # Only a token history, not a byte prefix or a grammar state, identifies
    # the same input to the model. A budget may remove some candidate IDs.
    shared={}
    for t in [*trials,altered]:
        forced=t is altered
        data=b''
        q=0
        history=t['history']
        assert len(t['trace'])==len(history)==len(t['scores'])
        for step,(state,left,ids,choice,top) in enumerate(t['trace']):
            assert q==state and left==t['limit']-step
            assert ids==sorted(allowed(m,q,left,eos))
            assert choice==history[step] and choice in ids
            scores=t['scores'][step]
            assert len(scores)==len(ids) and all(map(isfinite,scores)), 'invalid candidate scores'
            prefix=tuple(history[:step])
            first,seen=shared.setdefault(prefix,(top,{}))
            assert top==first, f'conflicting full-vocabulary argmax after {prefix}'
            for i,z in zip(ids,scores,strict=True):
                previous=seen.setdefault(i,z)
                assert previous==z, f'conflicting score for {i} after {prefix}'
            best=ids[scores.index(max(scores))]
            if top in ids:
                assert top==best
            if forced and step==2:
                assert choice==3252 and choice!=best, 'expected an actual intervention'
            else:
                assert choice==best, f'unexpected intervention at step {step+1}'
            if choice==eos:
                assert step==len(history)-1
                validate(data)
            else:
                data+=vocab[choice]
                q=m[0][q][choice]
        if not history:
            assert not allowed(m,q,t['limit'],eos)
        else:
            assert history[-1]==eos
        assert t['text']==data.decode()

    short,long=by_limit[13],by_limit[14]
    assert short['history'][:4]==long['history'][:4]==[4913,99700,788,1], 'lost control prefix'
    assert short['trace'][4][0]==long['trace'][4][0]==8
    assert 104318 not in short['trace'][4][2] and 104318 in long['trace'][4][2]
    assert short['trace'][4][4]==long['trace'][4][4]==104318
    assert altered['history'][:3]==[4913,99700,3252] and short['history'][2]==788
    for t in [*trials,altered]:
        print('forced' if t is altered else 'limit',t['limit'],'used',len(t['history']),
              t['text'] or 'no feasible path')
    print('13 vs 14 common candidates per step',
          [len(set(a[2]) & set(b[2])) for a,b in zip(short['trace'][:5],long['trace'][:5])],
          'identical scores')


def word_table(w):
    # For this vocabulary Hi and Ho each have exactly two spellings.
    assert w['eos']==151645
    table={}
    for row in w['rows']:
        key=tuple(row['prefix'])
        assert key not in table, 'duplicate word prefix'
        lp=row['logp']
        assert len(lp)==len(set(row['allowed'])) and all(isfinite(x) and x<=0 for x in lp)
        table[key]={x:exp(p) for x,p in zip(row['allowed'],lp,strict=True)}
        assert fsum(table[key].values())<=1+1e-12
    assert set(table)=={(),(39,),(39,72),(39,78),(13048,),(47978,)}
    assert set(table[()])=={39,13048,47978} and set(table[(39,)])=={72,78}
    assert all(set(row)=={w['eos']} for s,row in table.items() if s not in ((),(39,)))
    return table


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
    table=word_table(w)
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
