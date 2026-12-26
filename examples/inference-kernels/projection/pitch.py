"""Measure the same double-buffered graph, changing only Stage::ab's pitch in a private build."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SRC=Path(__file__).resolve().parent
RUN=SRC.parent/'runs'
METRICS=['sm__ctas_launched.sum','sm__inst_executed_pipe_tensor.sum',
         'smsp__inst_executed.sum','l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
         'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum','l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum',
         'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum']


def collect(pitch,report):
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        src=Path(tmp)/'projection'
        target=Path(tmp)/'runs'
        src.mkdir()
        target.mkdir()
        for name in ('contest.py','choose.py','multiply.py','common.py'):
            shutil.copy2(SRC/name,src/name)
        for name in ('library.so','cutlass.so'):
            shutil.copy2(RUN/name,target/name)
        cu=(SRC/'tiles.cu').read_text()
        assert cu.count('half ab[64][24];')==1
        (src/'tiles.cu').write_text(cu.replace('half ab[64][24];',f'half ab[64][{pitch}];'))
        subprocess.run(['nvcc','-std=c++17','-arch=sm_89','-O3','-lineinfo','-shared',
                        '-Xcompiler=-fPIC',src/'tiles.cu','-o',target/'tiles.so'],check=True)
        subprocess.run(['ncu','--replay-mode','app-range','--cache-control','none',
                        '--clock-control','none','--metrics',','.join(METRICS),'--export',report,
                        sys.executable,src/'contest.py','profile','64','two'],check=True)


def main():
    samples={}
    for pitch in (16,24,32,40):
        report=RUN/f'pitch-{pitch}.ncu-rep'
        if '--read' not in sys.argv and not report.exists():
            collect(pitch,report)
        raw=subprocess.check_output(['ncu','-i',report,'--print-units','base','--csv']).decode()
        report.with_suffix('.csv').write_text(raw)
        rows=[r for r in csv.DictReader(raw.splitlines()) if r.get('Metric Name') in METRICS]
        assert len(rows)==len(METRICS) and {r['Metric Name'] for r in rows}==set(METRICS)
        samples[pitch]={r['Metric Name']:int(r['Metric Value'].replace(',','')) for r in rows}
        print(pitch,samples[pitch],flush=True)
    (RUN/'pitch.json').write_text(json.dumps(dict(calls=12,samples=samples),indent=2)+'\n')


if __name__=='__main__':
    main()
