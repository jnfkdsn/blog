"""Separate the selected projection range from calibration and timing."""
import argparse
import csv
import json
from pathlib import Path
import subprocess as sp
import sys

METRICS = ['sm__ctas_launched.sum','sm__inst_executed_pipe_tensor.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum',
           'lts__t_sectors_op_read.sum','dram__bytes_read.sum','dram__bytes_write.sum']


def collect(folder, read=False):
    folder.mkdir(parents=True,exist_ok=True)
    runs={}
    for m,path in [(1,'fp16'),(1,'unpack'),(32,'fp16'),(32,'unpack'),
                   (32,'marlin'),(32,'int8'),(32,'dynamic')]:
        name=folder/f'{m}-{path}'
        if not read:
            sp.run(['ncu','--replay-mode','app-range','--cache-control','none',
                    '--clock-control','none','--metrics',','.join(METRICS),'--export',name,
                    sys.executable,Path(__file__).with_name('linear.py'),'--rows',str(m),
                    '--profile',path],check=True)
        text=sp.check_output(['ncu','-i',name.with_suffix('.ncu-rep'),'--print-units',
                             'base','--csv'],text=True)
        name.with_suffix('.csv').write_text(text)
        rows=[r for r in csv.DictReader(text.splitlines()) if r.get('Metric Name') in METRICS]
        assert len(rows)==len(METRICS)
        runs[name.name]={r['Metric Name']:int(r['Metric Value'].replace(',','')) for r in rows}
        assert set(runs[name.name])==set(METRICS)
    (folder/'counts.json').write_text(json.dumps(dict(calls=8,counts=runs),indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--read',action='store_true')
    opt=ap.parse_args()
    collect(opt.folder,opt.read)
