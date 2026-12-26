"""Select two NVTX ranges from submit.py. SQLite schema tested with nsys 2026.1.3."""
from pathlib import Path
import json
import sqlite3
import sys


def extract(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True) as db:
        result = {}
        for name in ('python', 'cpp'):
            (t0, t1, thread), = db.execute(
                'select start,end,globalTid from NVTX_EVENTS where text=?', (name,))
            pairs = []
            for cid, a, b, s, e, stream, gx, bx in db.execute("""
                    select h.correlationId, h.start, h.end, k.start, k.end,
                           k.streamId, k.gridX, k.blockX
                    from CUPTI_ACTIVITY_KIND_RUNTIME h
                    join StringIds api on api.id=h.nameId
                    join CUPTI_ACTIVITY_KIND_KERNEL k on k.correlationId=h.correlationId
                    join StringIds fn on fn.id=k.shortName
                    where h.globalTid=? and h.start>=? and h.end<=?
                      and api.value like 'cudaLaunchKernel%' and fn.value like '%row_sum%'
                    order by h.start""", (thread, t0, t1)):
                pairs.append(dict(id=cid, api=[a-t0,b-a], gpu=[s-t0,e-s],
                                  stream=stream, gridX=gx, blockX=bx))
            if len(pairs)!=16 or len({p['stream'] for p in pairs}) != 1:
                raise ValueError('expected one process, one stream, 16 row_sum launches per region')
            (start, end), = db.execute("""
                    select start,end from CUPTI_ACTIVITY_KIND_RUNTIME
                    join StringIds on nameId=id
                    where globalTid=? and start>=? and end<=?
                      and value like 'cudaStreamSynchronize%'""", (thread, t0, t1))
            result[name]=dict(marker_ns=t1-t0, sync=[start-t0,end-start], pairs=pairs)
        return result


if __name__ == '__main__':
    if len(sys.argv)>1:
        print(json.dumps(extract(sys.argv[1]), indent=2))
    else:
        path = Path(__file__).resolve().parent/'results'/'nsys.json'
        for label, region in json.loads(path.read_text()).items():
            pairs = region['pairs']
            span = sum(pairs[-1]['gpu']) - pairs[0]['gpu'][0]
            busy = sum(p['gpu'][1] for p in pairs)
            print(label, 'launches',len(pairs), 'kernel sum, span, gaps (us)',
                  busy/1000, span/1000, (span-busy)/1000)
            api = [p['api'] for p in pairs]
            print('between host calls (us)', (sum(api[-1])-api[0][0]-sum(a[1] for a in api))/1000)
            start, dur = region['sync']
            print('sync start, end, duration (us)', start/1000, (start+dur)/1000, dur/1000)
