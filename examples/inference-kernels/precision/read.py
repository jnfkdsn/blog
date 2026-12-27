"""Recalculate the comparisons in chapters 35–39, using Python 3.10+ only."""
import json
import sys
from pathlib import Path
from statistics import mean,median
from math import exp, isclose
from itertools import chain

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results'


def load(name):
    path=ROOT/(name+'.json')
    if name=='counts' and not path.is_file():
        path=ROOT/'ncu/counts.json'
    return json.loads(path.read_text())


def table(name,row,factor=1):
    t=row['time']
    values={k:median(v)/factor for k,v in t['samples'].items()}
    for k,v in values.items():
        assert isclose(v*factor,t['us'][k]) and len(t['samples'][k])==len(t['order'])
    assert all(sorted(o)==sorted(values) for o in t['order'])
    print(name,' '.join(f'{k}={v:.2f}' for k,v in values.items()))
    return t['samples']


def execution():
    for tag in ('','-again'):
        data=load('linear'+tag)
        for m,row in data['data'].items():
            assert max(row['same'].values())<.003
            t=table('M='+m,row)
            wins=sum(a<b for a,b in zip(t['marlin'],t['fp16']))
            print('  Marlin faster in',wins,'of',len(t['fp16']))
        for name in ('buffers','reuse'):
            r=load(name+tag)
            table(name,r,r['projections'])
        for n,row in load('decode'+tag)['data'].items():
            assert row['bytes']==16*(48*(2*int(n)-32)+32*256)
            assert max(row[k] for k in ('gap','join','same','cached','join_gap'))<2.e-5
            table('history '+n,row)
    c=load('counts')
    for k,v in c['counts'].items():
        print(k,{metric:n/c['calls'] for metric,n in v.items()})
    for name,d in load('blocks')['rows'].items():
        print(name,d['storage'],d['quant'],d.get('execution'),d.get('ops'))


def flat(batches,key,attr):
    return list(chain.from_iterable(b['rows'][key][attr] for b in batches))


def score(batches):
    target=list(chain.from_iterable(b['target'] for b in batches))
    ref=flat(batches,'base','top')
    for name in batches[0]['rows']:
        hit=flat(batches,name,'top')
        tv=flat(batches,name,'tv')
        loss=flat(batches,name,'nll')
        assert len(tv)==len(hit)==len(ref)==len(loss)==len(target)
        counts=[0]*4
        for r,c,t in zip(ref,hit,target):
            counts[2*int(r==t)+int(c==t)]+=1
        print(name,'TV %.6f  NLL %.6f'%(mean(tv),mean(loss)),
              'hits',counts[3]+counts[1],'lost',counts[2],'gained',counts[1],
              'argmax changes',sum(a!=b for a,b in zip(ref,hit)))
    print('send vs split TV',mean(chain.from_iterable(b['send_split'] for b in batches)))


def quality():
    d=load('quality')
    assert len(d['singles'])==28
    rank=sorted(range(28),key=lambda i:-mean(d['singles'][i]['tv']))
    assert rank[:3]==d['keep']
    print('FP16 exceptions',rank[:3])
    for i in rank:
        print(i,d['local'][str(i)],mean(d['singles'][i]['tv']))
    for k in ('activation','axes'):
        for layer,items in d[k].items():
            print(k,layer,items)
    rows=d['batches']
    assert [r['seed'] for r in rows]==[3900,*range(3901,3905),*range(4931,4936)]
    assert len({tuple(x) for r in rows for x in r['ids']})==80
    for batches in (rows[:1],rows[1:5],rows[5:]):
        print('first seed',batches[0]['seed'])
        score(batches)
    for pair in d['free']:
        for name in ('greedy','sample'):
            p,q=[pair[name][k]['ids'] for k in ('base','w4')]
            first=next((i for i,(a,b) in enumerate(zip(p,q)) if a!=b),None)
            print(name,first,pair[name]['base']['text'],pair[name]['w4']['text'])
            if name=='greedy' and first is not None:
                gap=pair['fork']
                assert gap['step']==first and gap['gap']<=2*gap['tv']+1e-7


def interventions():
    for r in load('edges')['tests']:
        print(r['mode'],r['byte'],r['expected'],r['actual'])
    full=load('quality')['batches']
    for part in (full[1:5],full[5:]):
        loc=[]
        for b in part:
            for ids,t in zip(b['ids'],b['target']):
                assert ids.count(t)==1
                loc.append(ids.index(t))
        certified=sum(m>2*v for m,v in zip(flat(part,'base','margin'),flat(part,'w4','tv')))
        print('target positions',sorted(set(loc)),'in first 64',sum(i<64 for i in loc),
              'guaranteed same top token',certified,'of',len(loc))
    d=load('sides')
    batches=d['batches']
    assert [(b['seed'],b['target']) for b in batches]==[(b['seed'],b['target']) for b in full[5:]]
    print('repeated summaries match', [b['matched'] for b in batches])
    target=list(chain.from_iterable(b['target'] for b in batches))
    for k in batches[0]['rows']:
        cond='vs_scaled' if k in batches[0]['vs_scaled'] else 'vs_kv'
        diff=mean(x for b in batches for x in b[cond][k])
        print(k,'hits',sum(i==j for i,j in zip(flat(batches,k,'top'),target)),
              'TV',mean(flat(batches,k,'tv')),cond,diff)
    # Same prefix, four forwards. Report every joint-only change of the winner.
    for original, extra in zip(full[5:], batches, strict=True):
        assert extra['matched']
        paths=[original['rows']['base'], *(extra['rows'][k] for k in ('key','value','kv'))]
        for i,answer in enumerate(extra['target']):
            top=[r['top'][i] for r in paths]
            if top[0]==top[1]==top[2]!=top[3]:
                print('joint only',extra['seed'],i+1,'answer',answer,'top',top,
                      'p(answer)',[round(exp(-r['nll'][i]),5) for r in paths])
    for i,j in [('both','device'),('kv','post'),('kv','long')]:
        changes=[(a==y,b==y) for a,b,y in zip(flat(batches,i,'top'),flat(batches,j,'top'),target) if a!=b]
        print(i,'->',j,'changed',len(changes),'lost',sum(a for a,b in changes),'gained',sum(b for a,b in changes))
    print('device vs restored',mean(x for b in batches for x in b['device_vs_restored']))
    for row in d['trace']:
        print('down',row)


if __name__=='__main__':
    execution()
    quality()
    interventions()
