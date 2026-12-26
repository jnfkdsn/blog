"""Nsight Compute application range replay. Do not mix with the timing run."""
import subprocess as sp
import sys, re, csv, json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'runs'
metrics=['sm__ctas_launched.sum','sm__inst_executed_pipe_tensor.sum',
         'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
         'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum',
         'dram__bytes_read.sum','dram__bytes_write.sum']
result={}
for name in ('skip','full','dense'):
    f=root/('attn-'+name)
    if '--read' not in sys.argv:
        sp.run(['ncu','--replay-mode','app-range','--cache-control','none','--clock-control','none',
                '--metrics',','.join(metrics),'--export',f,sys.executable,'forward.py',name],check=True)
    content=sp.check_output(['ncu','-i',str(f)+'.ncu-rep','--print-units','base','--csv']).decode()
    f.with_suffix('.csv').write_text(content)
    rows=[r for r in csv.DictReader(content.splitlines()) if r.get('Metric Name') in metrics]
    assert len(rows)==len(metrics)
    result[name]={r['Metric Name']:int(r['Metric Value'].replace(',','')) for r in rows}
binary=root/'prefill-64-True.cubin'
sass=sp.check_output(['cuobjdump','-sass',binary]).decode()
result['static']={op:sass.count(op) for op in ('HMMA.16816.F32.BF16','MUFU.EX2','LDGSTS','LDSM')}
print(result)
(root/'observe.json').write_text(json.dumps(result,indent=2)+'\n')
