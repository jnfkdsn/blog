"""Recompute the examples with just Python, or inspect one ncu --csv export."""
from pathlib import Path
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
REQ = 'l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum'
SEC = 'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum'
L2 = 'lts__t_sectors_srcunit_tex_op_read'
HIT, MISS = (L2 + '_lookup_' + k + '.sum' for k in ('hit', 'miss'))
DRAM = 'dram__bytes_read.sum'
METRICS = (REQ, SEC, L2 + '.sum', HIT, MISS, DRAM)


def read_export(path):
    """One report, one selected kernel launch or range, base units, English locale."""
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or len({(r['ID'], r['Kernel Name']) for r in rows}) != 1:
        raise ValueError('select one kernel or one range per report')
    values = {}
    for r in rows:
        key = r['Metric Name']
        if key not in METRICS:
            continue
        unit = 'byte' if key == DRAM else 'request' if key == REQ else 'sector'
        if r['Metric Unit'] != unit or key in values:
            raise ValueError('expected a single counter in base units: ' + key)
        values[key] = int(r['Metric Value'].replace(',', ''))
    if not values:
        raise ValueError('no supported counter in report')
    return dict(kernel=rows[0]['Kernel Name'], grid=rows[0].get('Grid Size'),
                block=rows[0].get('Block Size'), counters=values)


def show(data):
    for case in data['small']:
        t = case['counters']
        print('offset', case['offset'], 'requests', t[REQ], 'sectors', t[SEC],
              'data sectors/request', (t[SEC]-8)/(t[REQ]-8), 'L2 read', t[L2+'.sum'],
              'miss', t[MISS], 'DRAM B', t[DRAM])
    print('sample run arrays launches hit miss miss% misses/launch')
    for case in data['working_set']:
        t, n = case['counters'], case['launches']
        h, m = t[HIT], t[MISS]
        print(case['scope'], case['run'], case['arrays'], n, h, m,
              f'{100*m/(h+m):.3f}', f'{m/n:.2f}')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        show(json.loads((HERE/'results'/'ncu.json').read_text()))
    else:
        for name in sys.argv[1:]:
            print(json.dumps(read_export(name), indent=2))
