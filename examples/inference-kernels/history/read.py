"""Check the printed work estimates and follow the evidence from PTX to device counters."""
from pathlib import Path
from statistics import median, mean, quantiles
import json
import re
from math import ceil
from collections import Counter

root = Path(__file__).with_name('results')


def data(name):
    return json.loads((root/(name+'.json')).read_text())


def times(group):
    assert all(median(v['samples']) == v['us'] for v in group.values())
    print('  '.join(f"{k} {v['us']:.2f}" for k,v in group.items()))


def work(L,m,r=512,c=128,v=128,p=64):
    return [L*r*(k*c+t*v)+m*r*((1-k)*c+(1-t)*v)
            +m*L*(p+(c if k else r)+(v if t else r))
            for k,t in ((1,1),(1,0),(0,1),(0,0))]


def loads(name):
    text = (root/'loads.txt').read_text().split('== '+name+'\n')[1].split('== ')[0]
    lines = Counter(int(line.split()[0]) for line in text.splitlines() if 'ld.global.' in line)
    # Compare scalar, pair and four-word vector load counts with the cubin.
    widths = Counter(re.findall(r'LDG\.E(?:\.\d+)?\b',text))
    assert widths['LDG.E'] == text.count('ld.global.b32')
    assert widths['LDG.E.64'] == text.count('ld.global.v2.b32')
    assert widths['LDG.E.128'] == text.count('ld.global.v4.b32')
    assert sum(widths.values()) == sum(lines.values())
    return lines


def sectors(calls,g,b):
    # For these aligned, full blocks only. Count per instruction and warp,
    # including repeated addresses across DIFFERENT instructions.
    main = loads(f'g{g}b{b}')
    finish = loads('finish8')
    assert main == {22:g//2,23:g//16,29:b//2+b//16+1,32:b//2,33:b//16}
    assert finish == {54:9,59:8}
    # One 16-byte load per lane, so 16 sectors per fully coalesced warp.
    warps = calls * (128//g) * 8 * 4
    steps = warps * (256//b)
    finish_warps = calls * 128 * 4
    return dict(kv=steps*(main[32]+main[33])*16,
                q=warps*(main[22]+main[23])*16,
                local=finish_warps*finish[59]*16,
                lse=finish_warps*(8+8),  # 8 broadcasts, then one 8-sector load
                ids=steps*main[29])     # one sector per slot load in this layout


if __name__ == '__main__':
    print('old prefix L=4096, 16 heads, MACs KV/K/V/none; measured microseconds')
    for m, cases in data('routes')['gpu'].items():
        print(m,[16*x for x in work(4096,int(m))])
        times(cases)
        if m in ("164","192"):
            print("KV quartiles",quantiles(cases["KV"]["samples"],n=4))
    for label, group in data('gather')['times'].items():
        print(label)
        times(group)
    f = data('footprint')
    print('pages per tile', {k:mean(t) for k,t in f['pages_per_tile'].items()})
    times(f['times'])
    ncu = data('counters')
    for case,g,b in [('score',16,16),('wide',32,16),('tile32',16,32)]:
        text = (root/f'g{g}b{b}.txt').read_text()
        lines = Counter(int(s.split()[0]) for s in text.splitlines() if 'mma.sync.' in s)
        # One output tile across four warps spans 32 columns.
        expected = {34:(g//16)*4*ceil(b/32),35:(g//16)*32*ceil(b/32),
                    42:(g//16)*(512//32)*(b//16)}
        assert dict(lines)==expected and text.count('HMMA.')==sum(lines.values())
        counts=ncu['counts'][case]
        total = ncu['calls']*(128//g)*(2048//b)*4*sum(lines.values())
        assert total==counts['sm__inst_executed_pipe_tensor.sum']
        assert ncu['calls']*(128//g*8+128)==counts['sm__ctas_launched.sum']
        split = sectors(ncu['calls'],g,b)
        assert sum(split.values())==counts['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum']
        print(case,lines,total,'sectors',split,sum(split.values()))
    for name in ('physical','packed'):
        for key,value in ncu['counts']['score'].items():
            if not key.startswith('dram'):
                assert value==ncu['counts'][name][key]
    for r in ['4','128']:
        print('group length',r)
        times(data('pool')[r])
