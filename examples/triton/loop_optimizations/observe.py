"""Run one loop pass, retain real before/after IR, check both complete kernels."""
import argparse,json,os,re,subprocess
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
HERE=Path(__file__).resolve().parent
CASES=['cse_equal','cse_initial','cse_update','licm_read','licm_write','unroll','flatten']

def main():
    p=argparse.ArgumentParser();p.add_argument('--triton-opt',required=True,type=Path)
    p.add_argument('--out',type=Path,default=HERE.parent/'results/loop_optimizations')
    p.add_argument('--check',action='store_true');p.add_argument('--unroll-factor',type=int,default=2)
    p.add_argument('--cases',nargs='+',choices=CASES,default=CASES)
    args=p.parse_args();assert triton.__version__=='3.8.0' and args.unroll_factor>=1
    args.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/loop_optimizations'))
    if args.check:import torch
    report={'version':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','gpu':args.check,'target':'sm_89','unroll_factor':args.unroll_factor,'cases':{}}
    for name in args.cases:
        folder=args.out/name;folder.mkdir(exist_ok=True);s=(HERE/(name+'.mlir')).read_text()
        if name=='unroll':s=s.replace('tt.loop_unroll_factor = 2',f'tt.loop_unroll_factor = {args.unroll_factor}')
        (folder/'before.ttir').write_text(s)
        flag='--triton-loop-aware-cse' if name.startswith('cse') else '--triton-licm' if name.startswith('licm') else '--triton-loop-unroll' if name=='unroll' else '--tritongpu-fuse-nested-loops'
        flags=[flag]
        if name=='flatten':flags+=['--canonicalize','--cse']
        cmd=[str(args.triton_opt.resolve()),str(folder/'before.ttir'),*flags,'--verify-each']
        run=subprocess.run(cmd,capture_output=True,text=True,check=True);(folder/'after.ttir').write_text(run.stdout);(folder/'pass.log.txt').write_text(run.stderr)
        row={'pass_flags':flags,'tests':[]}
        for stage in ['before','after']:
            dest=folder/stage;dest.mkdir(exist_ok=True)
            kernel=triton.compile(str((folder/(stage+'.ttir')).resolve()),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':1})
            for ext in ['ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(kernel.asm[ext])
            if args.check:
                inputs=[(n,v) for n in [0,1,2,3,5,8] for v in ([-2,3] if name.startswith('cse') else [False,True] if name.startswith('licm') else [0,1,3] if name=='flatten' else [0])]
                for n,v in inputs:
                    out=torch.full((4,),-777,device='cuda',dtype=torch.int32)
                    if name.startswith('cse'):
                        kernel[(1,1,1)](out,n,v)
                        expected=[n*v,n*(v+(name=='cse_update'))+(name=='cse_initial')]
                    elif name.startswith('licm'):
                        x=torch.tensor([3],device='cuda',dtype=torch.int32)
                        kernel[(1,1,1)](x,out,n,v)
                        expected=[0 if not v else 6*n+(n*(n-1) if name=='licm_write' else 0)]
                        torch.cuda.synchronize();assert x.item()==3+(n if name=='licm_write' and v else 0)
                    elif name=='unroll':kernel[(1,1,1)](out,n);expected=[5+n*(n-1)//2]
                    else:
                        kernel[(1,1,1)](out,n,v)
                        expected=[1100*n+10*v*n*(n-1)//2+n*v*(v-1)//2]
                    torch.cuda.synchronize();assert out[:len(expected)].tolist()==expected,(name,stage,n,v,out.tolist(),expected)
                    assert bool((out[len(expected):]==-777).all())
                    row['tests'].append({'stage':stage,'n':n,'parameter':v,'expected':expected,'guard_ok':True})
        report['cases'][name]=row;print(name,len(row['tests']),flush=True)
    if args.check:report['device']=torch.cuda.get_device_name()
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
