"""Collect only the metrics used for one comparison. Existing reports stay intact."""
import subprocess as sp
from pathlib import Path
import sys, csv, json

base=Path(__file__).resolve().parent.parent/'runs'
work='sm__ctas_launched.sum,sm__inst_executed_pipe_tensor.sum,smsp__cycles_elapsed.sum,smsp__cycles_active.sum,smsp__inst_executed.sum'
waits='smsp__warps_active.sum,smsp__warps_issue_stalled_long_scoreboard.sum,smsp__warps_issue_stalled_short_scoreboard.sum,smsp__warps_issue_stalled_barrier.sum'
shared='l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum'
localmem='l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,dram__bytes_read.sum,dram__bytes_write.sum'
fma='smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__inst_executed_pipe_fma.sum'
scalar=['dot','block','plain','pad']
row=['narrow','wide','reload','separate']
choices=scalar+['one','two','edge']+row+['scalar-'+name for name in scalar]

def read(path):
    with path.open() as f:
        return {r['Metric Name']: int(r['Metric Value'].replace(',',''))
                for r in csv.DictReader(f) if r.get('Metric Value')}

def sample(key):
    if key not in choices:
        raise ValueError(choices)
    stem=base/key
    cmd=['multiply.py',key.removeprefix('scalar-')]
    metrics=','.join((work,waits,shared))
    replay=['--replay-mode','app-range']
    if key.startswith('scalar-'):
        replay=['--profile-from-start','off','--launch-count','1','--replay-mode','kernel']
        metrics=fma
    elif key=='edge':
        cmd=['multiply.py','two','35','37','40']
    elif key in row:
        cmd=['fuse.py',key]
        metrics=localmem+','+shared
    sp.run(['ncu',*replay,'--cache-control','none','--clock-control','none',
            '--metrics',metrics,'--export',stem,sys.executable,*cmd],check=True)
    result=sp.check_output(['ncu','-i',stem.with_suffix('.ncu-rep'),'--print-units','base','--csv'])
    stem.with_suffix('.csv').write_bytes(result)
    return read(stem.with_suffix('.csv'))

if __name__=='__main__':
    base.mkdir(exist_ok=True)
    if not sys.argv[1:]:
        print('Available:',*choices)
    for name in sys.argv[1:]:
        print(name,json.dumps(sample(name),indent=2))
