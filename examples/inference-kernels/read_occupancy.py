"""Recompute the comparison offline. Optionally read one app-range CSV or timing JSON."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

results = Path(__file__).resolve().with_name('results')
kinds = ('w1', 'w4', 'independent')


def times(d):
    event = d.get('event_us')
    if not event:
        # Original experiment. Retain event time only, ignore offset control.
        samples = d['rows']['4096']['samples']
        event = {k:[pair[0] for pair in samples[k]] for k in kinds[:2]}
    print('medians (us per launch)', {k:round(median(v),4) for k,v in event.items()})
    for key in event:
        if key == 'w4':
            continue
        delta = [x-y for x,y in zip(event['w4'],event[key],strict=True)]
        print('  w4 minus',key,'median %.5f us'%median(delta),'positive',sum(x>0 for x in delta),'/',len(delta))


def read_csv(path):
    with open(path,newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r['Kernel Name']!='range' for r in rows):
        raise ValueError('need a single app-range report with --print-units base')
    raw = {r['Metric Name']:int(r['Metric Value'].replace(',','')) for r in rows}
    if len(rows) != len(raw):
        raise ValueError('more than one result')
    return raw


def show(d, rows, max_warps, kind=None):
    # Never combine numerator and denominator from different reports.
    def count(name):
        return d[name+'.sum']
    if 'sm__ctas_launched.sum' in d:
        blocks = count('sm__ctas_launched')
        occ = count('sm__warps_active') / count('sm__cycles_active') / max_warps
        print('CTA',blocks,'occupancy %.3f%%'%(100*occ),
              'warp inst/row %.5f'%(count('smsp__inst_executed')/rows),
              'shared loads/stores per row',
              count('smsp__inst_executed_op_shared_ld')/rows,
              count('smsp__inst_executed_op_shared_st')/rows)
        if kind and blocks != rows//(4 if kind=='independent' else 1):
            print('  WARNING: CTA counter differs from launch geometry')
    elif 'smsp__warps_eligible.sum' in d:
        cycles = count('smsp__cycles_active')
        print('SMSP active %.3f eligible %.3f issue %.3f%%'%(
            count('smsp__warps_active')/cycles, count('smsp__warps_eligible')/cycles,
            100*count('smsp__issue_active')/cycles))
    elif 'smsp__warps_issue_stalled_barrier.sum' in d:
        print('barrier %.3f%% of active warp cycles'%(
            100*count('smsp__warps_issue_stalled_barrier')/count('smsp__warps_active')))
    else:
        inst, active = count('smsp__inst_executed'),count('smsp__cycles_active')
        print('warp inst/row %.5f, inst/active cycle %.5f, active SMSP cycles/row %.3f'%(
            inst/rows, inst/active, active/rows),
            'issue/active %.3f%% issue/elapsed %.3f%%'%(
            100*count('smsp__issue_active')/active,
            100*count('smsp__issue_active')/count('smsp__cycles_elapsed')))


def main():
    archive = json.loads((results/'schedulers.json').read_text())
    config = archive['config']
    n = config['rows']*config['repeat']
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.suffix=='.csv':
            # Only the same workload. Supply the hardware limit for your GPU.
            if len(sys.argv)!=3:
                raise SystemExit('usage: read_occupancy.py report.csv MAX_WARPS_PER_SM')
            show(read_csv(path), n, int(sys.argv[2]))
        else:
            times(json.loads(path.read_text()))
        return
    for name in ('timings','repeat','paired1','paired2'):
        print(name)
        times(json.loads((results/(name+'.json')).read_text()))
    print(config)
    for kind in kinds:
        for group,reports in archive[kind].items():
            for index,entry in enumerate(reports,1):
                print(kind,group,index,end='  ')
                show(entry,n,config['max_warps_per_sm'],kind)


if __name__ == '__main__':
    main()
