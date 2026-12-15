"""Compile the saved native expansion itself to LLVM/PTX and check its outputs."""
import argparse,json,os
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
HERE=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=HERE.parent/'results/software_pipeline')
    ap.add_argument('--out',type=Path,default=HERE.parent/'results/software_pipeline/expansion')
    ap.add_argument('--stages',nargs='+',type=int,default=[1,2,3,4]);ap.add_argument('--check',action='store_true');args=ap.parse_args()
    os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/software_pipeline'))
    if args.check:import torch
    report={'triton':triton.__version__,'target':'sm_89','input':'native expanded.mlir snapshots compiled as TTGIR (no later TTGIR prefetch)','gpu':args.check,'cases':{}}
    for stages in args.stages:
        src=args.input/f'stages{stages}/expanded.mlir';d=args.out/f'stages{stages}';d.mkdir(parents=True,exist_ok=True)
        p=d/'input.ttgir';p.write_text(src.read_text());ker=triton.compile(str(p.resolve()),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':stages})
        for ext in ['llir','ptx']:(d/f'kernel.{ext}').write_text(ker.asm[ext])
        row={'shared_bytes':ker.metadata.shared,'tests':[]}
        if args.check:
            for k in [0,1,31,32,33,64,65,128,255,256]:
                for seed in [11,31]:
                    torch.manual_seed(seed);a=torch.randint(-2,3,(32,256),device='cuda').half();b=torch.randint(-2,3,(256,32),device='cuda').half();a[:,k:]=0;b[k:,:]=0;out=torch.full((1040,),-777.,device='cuda',dtype=torch.float32)
                    ker[(1,1,1)](a,b,out,triton.cdiv(k,32));torch.cuda.synchronize()
                    torch.testing.assert_close(out[:1024].reshape(32,32).double(),a[:,:k].double()@b[:k,:].double(),atol=0,rtol=0);assert bool((out[1024:]==-777).all())
                    row['tests'].append({'K':k,'tiles':triton.cdiv(k,32),'seed':seed,'exact':True,'guard_ok':True})
        report['cases'][f'stages{stages}']=row;print(stages,ker.metadata.shared,len(row['tests']),flush=True)
    if args.check:report['device']=torch.cuda.get_device_name()
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
