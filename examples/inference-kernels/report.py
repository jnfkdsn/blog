"""Read the supplied record on CPU, or a JSON file from bench.py."""
from pathlib import Path
from statistics import median, quantiles
import json
import sys

def us(samples, name, col=0):
    return median(row[col] for row in samples[name])

def report(d):
    print(d['env'])
    c=d['cal']
    bw=c['copy_bytes']/us(c['samples'],'copy')/1e3
    p=c['flops']/us(c['samples'],'fma')/1e3
    print("copy GB/s, FMA GFLOP/s, ratio",round(bw,2), round(p,2), round(p/bw,2))
    print("rows repeats | us: 1 warp, offset, 4 warps, wall(1) | useful GB/s(1) | Q1 Q3(1) | slower if shifted")
    for n,r in [('8',d['single']),*d['rows'].items()]:
        s=r['samples']
        u=us(s,'w1')
        q1,_,q3=quantiles([x for x,y in s['w1']],n=4)
        worse=sum(a[0]>b[0] for a,b in zip(s['shift'],s['w1']))
        print(n,r['repeat'],*(round(x,3) for x in
              [u,us(s,'shift'),us(s,'w4'),us(s,'w1',1),int(n)*1032/u/1000,q1,q3]),worse)
    base=us(d['rows']['65536']['samples'],'w1')
    for n in [98304,4096,8]:
        actual=us(d['rows'][str(n)]['samples'],'w1')
        print(n,"copy estimate, 64K estimate, observed (us):",
              *(round(x,4) for x in [n*1032/bw/1000,n*base/65536,actual]))

if __name__=='__main__':
    f=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('results')/'timings.json'
    report(json.loads(f.read_text()))
