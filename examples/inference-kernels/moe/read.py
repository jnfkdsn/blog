"""Recompute route counts, scheduler offsets and counter predictions offline."""
import json
from pathlib import Path
from statistics import median
import sys
from schedule import CASES, jobs

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results'


def read(name):
    return json.loads((root/(name+'.json')).read_text())


def times(data):
    for stat in data.values():
        assert len(stat['samples'])==15 and median(stat['samples'])==stat['us']
    return {k:round(v['us'],2) for k,v in data.items()}


def workers(suffix):
    for key, d in read("workers"+suffix)['data'].items():
        assert d['tasks']==list(map(list,jobs(CASES[key])))
        print(key,times(d['time']))
        short,long = (d['time'][k]['samples'] for k in ('claim1','claim4'))
        print('claim4 slower rounds',sum(b>a for a,b in zip(short,long)))
        for method, rows in d['records'].items():
            assert len(rows)==len(d['tasks'])
            finish = max(x[4] for x in rows)
            by_expert = {}
            for j,(w,s,b,t,z) in enumerate(rows):
                assert 0<=t<=z and 0<=w<24 and b<=j
                if method=='stripe':
                    assert w==j%24
                if method.startswith('claim'):
                    width=int(method[-1])
                    assert b==j//width*width and rows[b][0]==w
                e=d['tasks'][j][0]
                by_expert[e]=max(by_expert.get(e,0),z)
            print(method,finish,'ns, tied last tasks',
                  [j for j,x in enumerate(rows) if x[-1]==finish],
                  'experts',[e for e,z in by_expert.items() if z==finish])


def deepgemm():
    seen = {key:set() for key in ['row','end','mask','bad']}
    for line in (root/'upstream.txt').read_text().splitlines():
        name,*v = line.split()
        if name=='cfg':
            guess,m,n,k,cm,cn,stages,waves,cost=map(int,v)
            pred=((guess+m-1)//m)*32*16
            assert n==k==128 and cm*cn==2 and (pred+131)//132==waves
            print('expected',guess,'tile',m,n,'stages',stages,'estimate',pred)
        elif name=='count':
            m,reported,active=map(int,v[1:])
            counts=[64]*32 if v[0]=='even' else [193,63,0,0]*8
            assert reported==len(jobs(counts,m,16))
            assert active==len(jobs(counts,64,16))
            print(v[0],m,reported,active,'WGMMA',active*128)
        else:
            j,w,i,c,a,b,v0,v64=map(int,v)
            e,bn=divmod(b,384)
            assert j%4==w and bn==c*128 and 0<=c<3
            local=(a-e*256 if name=='mask' else a-[0,256,256,384][e])
            assert a==128*i+(256*e if name=='mask' else 0)
            assert local>=0 and local%128==0 and local<[129,0,2,70][e]
            assert v0==1 and v64==(local+64<[129,0,2,70][e])
            tag=(e,local,c)
            assert tag not in seen[name]
            seen[name].add(tag)
    assert len(seen['row'])==12 and seen['mask']==seen['row']==seen['end']
    assert seen['bad']=={t for t in seen['row'] if t[0]==0}
    print('12 valid tiles in all three layouts, wrong psum leaves',len(seen['bad']))
    q=read('scaled')['data']
    print('FP8 decoded vs original',q['quant_rel'],'kernel vs decoded',
          q['per_group']['rel_decoded'],'late',q['late']['rel_decoded'])


def layer(suffix):
    counter=read('counters')
    library=read('library')
    for name,d in read('layer'+suffix)['data'].items():
        assert sum((n+15)//16*16 for n in d['hist'])==d['used']
        print(name,d['used'],times(d['time']))
        if name not in CASES:
            continue
        r=counter['counts'][name]
        n=counter['calls']
        g=d['capacity']//16*8
        t=d['used']//16*8
        assert r['sm__ctas_launched.sum']==g*n
        mma=16*64*512//(16*8*16)
        assert r['sm__inst_executed_pipe_tensor.sum']==mma*t*n
        print('CTA',g,'active',t,'tensor',mma*t)
        config=library['configs'][name]
        m,b=(config['up'][k] for k in ('BLOCK_SIZE_M','BLOCK_SIZE_N'))
        assert m==64 and b==64 and config['used']==sum((x+m-1)//m*m for x in d['hist'])
        grid=(config['capacity']+m-1)//m*(512//b)
        active=config['used']//m*(512//b)
        tensor=active*(m*b*512//(16*8*16))
        r=library['counts'][name]
        assert r['sm__ctas_launched.sum']==grid*library['calls']
        assert r['sm__inst_executed_pipe_tensor.sum']==tensor*library['calls']
        print('vLLM CTA',grid,'active',active,'tensor',tensor)
    q=read('qwen')['data']
    assert sorted(r for r in q['order'] if r<16)==list(range(16))
    assert [v['divisor'] for v in q['calls']]==[8,1]
    for p,r in enumerate(q['order']):
        if r<16:
            assert q['map'][q['block_experts'][p//16]]==q['ids'][r//8][r%8]
    print('global experts',q['map'],'route error',q['routed_vs_same_inputs'])


if __name__=='__main__':
    deepgemm()
    for suffix in ('','-again'):
        print('process',suffix or 'first')
        workers(suffix)
        layer(suffix)
