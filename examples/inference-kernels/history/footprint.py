"""An alternative storage layout with the same selected keys. Run NCU separately."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from gather import torch, kernel, problem, reference, check
from timing import device, measure

REPS = 8
MODES = ['score', 'physical', 'packed', 'wide', 'tile32']
METRICS = ['sm__ctas_launched.sum', 'sm__inst_executed_pipe_tensor.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
           'l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum',
           'l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum', 'dram__bytes_read.sum']


def worker(mode):
    info = device(2200)
    q, logical, cache, _, pos, ids, *_ = problem()
    expected = reference(q, logical, pos)
    linear = torch.arange(len(ids), dtype=torch.int32, device='cuda')
    packed = cache.index_select(0, ids)
    readers = {'score':kernel(q, cache, ids),
               'physical':kernel(q, cache, ids.sort().values),
               'packed':kernel(q, packed, linear),
               'wide':kernel(q, cache, ids, group=32),
               'tile32':kernel(q, cache, ids, tile=32)}
    def copy_read():
        torch.index_select(cache, 0, ids, out=packed)
        return readers['packed']()
    if mode:
        run = readers[mode]
        check(run, expected)
        for _ in range(5):
            run()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for _ in range(REPS):
            run()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    cases = dict(readers, copy_read=copy_read)
    pages = {}
    for name, v in [('score', ids), ('physical', ids.sort().values), ('packed', linear)]:
        pages[name] = [len(chunk.unique()) for chunk in (v//64).split(16)]
    print(json.dumps(dict(device=info, pages_per_tile=pages, checks={k:check(f, expected)
                     for k, f in cases.items()}, times=measure(cases)), indent=2))


def counters(folder, read, only):
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for case in MODES:
        name = folder / ('history-' + case)
        if not read and (not only or case==only):
            subprocess.run(['ncu', '--replay-mode', 'app-range', '--cache-control', 'none',
                            '--clock-control', 'none', '--metrics', ','.join(METRICS), '--export',
                            name, sys.executable, __file__, '--case', case], check=True)
        raw = subprocess.check_output(['ncu', '-i', name.with_suffix('.ncu-rep'),
                                       '--print-units', 'base', '--csv']).decode()
        name.with_suffix('.csv').write_text(raw)
        rows = [r for r in csv.DictReader(raw.splitlines()) if r.get('Metric Name') in METRICS]
        assert len(rows) == len(METRICS)
        values = {r['Metric Name']: int(r['Metric Value'].replace(',', '')) for r in rows}
        assert set(values) == set(METRICS)
        result[case] = values
    (folder/'counters.json').write_text(json.dumps(dict(calls=REPS, counts=result), indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', choices=MODES)
    ap.add_argument('--ncu', type=Path)
    ap.add_argument('--read', action='store_true')
    opt = ap.parse_args()
    if opt.ncu:
        counters(opt.ncu, opt.read, opt.case)
    else:
        worker(opt.case)
