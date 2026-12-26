"""Explore submit.py's single-thread capture before deciding what to filter.

Offline by default. Export from Nsight Systems 2026.1.3 with --sqlite FILE.
All timestamps and durations in JSON are integer nanoseconds.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3


def extract(path):
    # Restrict this exporter to submit.py. Drop identifying metadata, absolute
    # times and C++ template arguments. Keep all records from the four tables.
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        ranges = list(db.execute('select start,end,text,globalTid from NVTX_EVENTS order by start'))
        host = list(db.execute("""
            select h.start,h.end,s.value,h.correlationId,h.globalTid
            from CUPTI_ACTIVITY_KIND_RUNTIME h join StringIds s on h.nameId=s.id
            order by h.start"""))
        if not host or {h[-1] for h in host+ranges} != {host[0][-1]}:
            raise ValueError('expected one host thread')
        if [r[2] for r in ranges] != ['python','cpp'] or ranges[0][1] > ranges[1][0]:
            raise ValueError('expected the two disjoint submit.py markers')
        base = min(host[0][0], ranges[0][0])
        markers = {n:[a-base,b-base] for a,b,n,_ in ranges}
        api = [dict(id=i, start=a-base, ns=b-a, name=re.sub(r'_v\d+$','',name))
               for a,b,name,i,_ in host]
        gpu = []
        for a,b,i,s,gx,gy,gz,bx,by,bz,short,fn in db.execute("""
                select k.start,k.end,k.correlationId,k.streamId,k.gridX,k.gridY,k.gridZ,
                       k.blockX,k.blockY,k.blockZ,s.value,v.value
                from CUPTI_ACTIVITY_KIND_KERNEL k
                join StringIds s on k.shortName=s.id join StringIds v on k.demangledName=v.id"""):
            op = next((x for x in ('FillFunctor','CompareEqFunctor','and_kernel_cuda') if x in fn), '')
            gpu.append(dict(id=i, start=a-base, ns=b-a, name=short, op=op,
                            stream=s, grid=[gx,gy,gz], block=[bx,by,bz]))
        for a,b,i,s,n,k in db.execute("""
                select start,end,correlationId,streamId,bytes,copyKind
                from CUPTI_ACTIVITY_KIND_MEMCPY"""):
            gpu.append(dict(id=i, start=a-base, ns=b-a, name='Memcpy', stream=s, bytes=n, kind=k))
        if len(set(a['id'] for a in api)) != len(api):
            raise ValueError('ambiguous CUDA correlation IDs')
        ids = {a['id'] for a in api if a['name'] in ('cudaLaunchKernel','cudaMemcpyAsync')}
        if len(ids) != len(gpu) or ids != {g['id'] for g in gpu}:
            raise ValueError('expected one device event per launch/copy')
        return dict(markers=markers, api=api, gpu=sorted(gpu,key=lambda x:x['start']))


def region(a, markers):
    for name, (start,end) in markers.items():
        if start <= a['start'] and a['start']+a['ns'] <= end:
            return name
    return 'outside'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--sqlite', type=Path, help='export a fresh capture to stdout')
    source.add_argument('--input', type=Path, help='explore a previously exported JSON capture')
    parser.add_argument('--range', choices=['python','cpp','outside'])
    parser.add_argument('--id', type=int, help='one correlation ID')
    parser.add_argument('--longest', action='store_true', help='sort by host API duration')
    args = parser.parse_args()
    if args.sqlite:
        if args.longest or args.range or args.id is not None:
            parser.error('use --sqlite FILE > trace.json first, then filter with --input trace.json')
        print(json.dumps(extract(args.sqlite), indent=1))
        return
    path = args.input or Path(__file__).with_name('results')/'survey.json'
    data = json.loads(path.read_text())
    gpu = {g['id']:g for g in data['gpu']}
    api = [a for a in data['api'] if (args.id is None or a['id']==args.id)
           and (args.range is None or region(a,data['markers'])==args.range)]
    if not api:
        parser.error('no matching API record')
    print('NVTX [start,end] ns', data['markers'])
    print(' id   marker   CPU start/us   duration/us   CUDA API                GPU start/us  duration/us  operation')
    if args.longest:
        api.sort(key=lambda a:-a['ns'])
    totals = defaultdict(list)
    for a in api:
        totals[a['name']].append(a['ns'])
        i = a['id']
        print(f"{i:3}  {region(a,data['markers']):8} {a['start']/1e3:11.3f} {a['ns']/1e3:12.3f}   {a['name']:23}",end='')
        if i in gpu:
            g = gpu[i]
            print(f"{g['start']/1e3:12.3f} {g['ns']/1e3:11.3f}   {g['name']}",g.get('op',''))
        else:
            print()
    print('CPU API totals (us)')
    for name,values in sorted(totals.items(),key=lambda pair:-sum(pair[1])):
        print(f"{name:23} {len(values):2}  {sum(values)/1e3:8.3f}  {sum(values)/sum(a['ns'] for a in api):5.1%}")


if __name__ == '__main__':
    main()
