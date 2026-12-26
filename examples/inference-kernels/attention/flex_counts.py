"""Count the same warmed forward as flex.py. Keep compilation and mask construction out."""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'runs'
CASES = ('linear', 'scatter', 'narrow')
REPS = 8
METRICS = ('sm__ctas_launched.sum', 'sm__inst_executed_pipe_tensor.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum',
           'dram__bytes_read.sum')


def worker(case):
    from flex import (Pool, layout, inverse, rules, torch, states, ROWS, preflight, diff,
                      GLOBAL, create_block_mask, flex_attention, QSIZE, KSIZE)
    preflight(1800)
    with torch.no_grad():
        run = torch.compile(flex_attention, dynamic=False, fullgraph=True)
        order = 'linear' if case == 'linear' else 'scatter'
        width = 129 if case == 'narrow' else 385
        p = Pool(states(), order=order)
        q = p.queries(ROWS)
        q4 = q.transpose(0,1)[None]
        k, v = layout(p)
        visible, relative, _ = rules(inverse(p), width)
        mask = create_block_mask(visible, 1, 1, QSIZE, KSIZE, device='cuda', BLOCK_SIZE=128)
        def call():
            return run(q4,k,v,score_mod=relative,block_mask=mask,enable_gqa=True,
                       kernel_options={"BLOCK_M":32,"BLOCK_N":64,"num_stages":2})
        ref, _ = p.oracle(q, ROWS, width, GLOBAL, True)
        assert diff(call()[0].transpose(0,1), ref)<.02
        print(case, mask.kv_num_blocks.tolist(), mask.full_kv_num_blocks.tolist(), flush=True)
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for _ in range(REPS):
            y = call()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        assert diff(y[0].transpose(0,1), ref)<.02


def collect(read):
    samples = {}
    for case in CASES:
        name = ROOT / ('flex-' + case)
        report = name.with_suffix('.ncu-rep')
        if not read:
            subprocess.run(['ncu','--replay-mode','app-range','--cache-control','none',
                '--clock-control','none','--metrics',','.join(METRICS),'--export',name,
                sys.executable,__file__,case],check=True)
        raw = subprocess.check_output(['ncu','-i',report,'--print-units','base','--csv']).decode()
        name.with_suffix('.csv').write_text(raw)
        rows = [r for r in csv.DictReader(raw.splitlines()) if r.get('Metric Name') in METRICS]
        assert len(rows) == len(METRICS) and {r['Metric Name'] for r in rows}==set(METRICS)
        samples[case] = {r['Metric Name']:int(r['Metric Value'].replace(',','')) for r in rows}
        print(case, samples[case], flush=True)
    (ROOT/'flex_counts.json').write_text(json.dumps(dict(calls=REPS,samples=samples),indent=2)+'\n')


if __name__ == '__main__':
    if sys.argv[1:] in ([], ['--read']):
        collect(bool(sys.argv[1:]))
    elif len(sys.argv)==2 and sys.argv[1] in CASES:
        worker(sys.argv[1])
    else:
        raise SystemExit('usage: python flex_counts.py [--read]')
