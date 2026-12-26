"""Application ranges include every kernel in one 12-operation graph replay."""
import csv, subprocess, sys, json
from pathlib import Path

root = Path(__file__).resolve().parents[1]/'runs'
metrics = ['sm__ctas_launched.sum','sm__inst_executed_pipe_tensor.sum',
           'smsp__inst_executed.sum','l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum','dram__bytes_read.sum']
records = {}
for m,key in [(64,'two'),(64,'cut64'),(64,'cut128'),(64,'g1'),(79,'cut64'),(79,'g1')]:
    name = f'compare-{m}-{key}'
    file = root / name
    if '--read' not in sys.argv:
        subprocess.run(['ncu','--replay-mode','app-range','--cache-control','none',
            '--clock-control','none','--metrics',','.join(metrics),'--export',file,
            sys.executable,Path(__file__).with_name('contest.py'),'profile',str(m),key],check=True)
    raw = subprocess.check_output(['ncu','-i',file.with_suffix('.ncu-rep'),
                                    '--print-units','base','--csv']).decode()
    file.with_suffix('.csv').write_text(raw)
    rows = [r for r in csv.DictReader(raw.splitlines()) if r.get('Metric Name') in metrics]
    assert len(rows)==len(metrics) and {r['Metric Name'] for r in rows}==set(metrics)
    records[name]={r['Metric Name']:int(r['Metric Value'].replace(',','')) for r in rows}
    print(name,records[name],flush=True)
(root/'contest_counts.json').write_text(json.dumps(dict(calls=12,samples=records),indent=2)+'\n')
