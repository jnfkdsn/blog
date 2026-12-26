"""Read the two marked regions, or extract a fresh copy from a Kineto JSON trace."""
from decimal import Decimal
from pathlib import Path
from statistics import median
import json
import sys

HERE = Path(__file__).resolve().parent


def extract(path):
    # Subtract the large timestamps first. Convert microseconds to integer nanoseconds.
    events = json.loads(Path(path).read_text(), parse_float=Decimal)['traceEvents']
    ranges = {}
    for group in ('python', 'cpp'):
        marker, = [e for e in events if e.get('cat') == 'user_annotation' and e['name'] == group]
        start = marker['ts']

        def times(e):
            return [int(round(1000 * (e['ts'] - start))), int(round(1000 * e['dur']))]

        host = sorted([e for e in events if e.get('cat') == 'cuda_runtime'
                       and e['tid'] == marker['tid'] and start <= e['ts'] < start + marker['dur']],
                      key=lambda e: e['ts'])
        sync, = [times(e) for e in host if e['name'] == 'cudaStreamSynchronize']
        pairs = []
        for cpu in host:
            if cpu['name'] != 'cudaLaunchKernel':
                continue
            cid = cpu['args']['correlation']
            gpu, = [e for e in events if e.get('cat') == 'kernel' and e['args']['correlation'] == cid]
            if 'row_sum' not in gpu['name']:
                raise ValueError('unexpected kernel in marked region')
            fields = {key: gpu['args'][key] for key in ('stream', 'grid', 'block')}
            pairs.append(dict(id=cid, api=times(cpu), gpu=times(gpu), **fields))
        if len(pairs) != 16 or len({p['stream'] for p in pairs}) != 1:
            raise ValueError('expected 16 launches on one stream')
        ranges[group] = dict(marker_ns=times(marker)[1], sync=sync, pairs=pairs)
    return ranges


def show():
    root = HERE / 'results'
    for mode, region in json.loads((root/'submission.json').read_text()).items():
        pairs = region['pairs']
        api = [p['api'] for p in pairs]
        print('between host calls (us)', (sum(api[-1])-api[0][0]-sum(a[1] for a in api))/1000)
        first, last = pairs[0]['gpu'], pairs[-1]['gpu']
        busy = sum(p['gpu'][1] for p in pairs)
        span = sum(last) - first[0]
        print(mode, 'kernel sum, span, gaps (us)', busy/1000, span/1000, (span-busy)/1000)
        print('id host start end | GPU start end (us)')
        for p in pairs:
            print(p['id'], *(f'{v/1000:.3f}' for k in ('api', 'gpu') for v in (p[k][0], sum(p[k]))))
    for i in (1, 2):
        times = json.loads((root/f'submit{i}.json').read_text())['wall_us']
        a, b = times['python'], times['cpp']
        print('wall (us per group)', i, median(a), median(b), 'cpp faster', sum(x>y for x,y in zip(a,b)))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        show()
    else:
        print(json.dumps(extract(sys.argv[1]), indent=2))
