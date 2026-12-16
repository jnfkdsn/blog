"""Address-dependent GEMM: index load -> tile loads -> dot."""
import argparse,json,os,re
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from labtools.pipeline import clean, native

@triton.jit
def gather_tiles(a,b,indices,c,tiles_count):
    i=tl.arange(0,32);j=tl.arange(0,32);r=tl.arange(0,32)
    acc=tl.full((32,32),0,tl.float32)
    for t in range(tiles_count):
        block=tl.load(indices+t)
        k=block*32+r
        av=tl.load(a+i[:,None]*256+k[None,:])
        bv=tl.load(b+k[:,None]*32+j[None,:])
        acc=tl.dot(av,bv,acc)
    tl.store(c+i[:,None]*32+j[None,:],acc)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--triton-opt',required=True,type=Path)
    ap.add_argument('--out',type=Path,default=HERE.parent/'runs/software_pipeline/indirect');ap.add_argument('--check',action='store_true');ap.add_argument('--stages',nargs='+',type=int,default=[2,3,4]);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/software_pipeline'))
    assert triton.__version__=='3.8.0'
    if args.check:import torch
    report={'triton':triton.__version__,'target':'sm_89','commit':'c01b6774b1865984607d89d89d3a10833de92037','gpu':args.check,'cases':{}}
    for stages in args.stages:
        d=args.out/f'stages{stages}';d.mkdir(exist_ok=True)
        sig={'a':'*fp16','b':'*fp16','indices':'*i32','c':'*fp32','tiles_count':'i32'}
        ker=triton.compile(ASTSource(gather_tiles,sig,attrs={(i,):[('tt.divisibility',16)] for i in range(4)}),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':stages})
        for ext in ['ttir','ttgir','llir','ptx']:(d/f'kernel.{ext}').write_text(ker.asm[ext])
        clean(d/'kernel.ttir',d/'ttir.mlir');clean(d/'kernel.ttgir',d/'ttgir.mlir')
        flags=['--convert-triton-to-tritongpu=target=cuda:89 num-warps=4','--tritongpu-coalesce','--tritongpu-F32DotTC=emu-tf32=true','--triton-nvidia-gpu-plan-cta','--tritongpu-remove-layout-conversions','--tritongpu-optimize-thread-locality','--tritongpu-accelerate-matmul','--tritongpu-remove-layout-conversions','--tritongpu-optimize-dot-operands','--triton-loop-aware-cse','--tritongpu-fuse-nested-loops','--canonicalize','--triton-licm','--canonicalize','--tritongpu-combine-tensor-select-and-if']
        native(args.triton_opt,d/'ttir.mlir',d/'before.mlir',flags)
        native(args.triton_opt,d/'before.mlir',d/'latency.mlir',[f'--tritongpu-assign-latencies=num-stages={stages}'])
        native(args.triton_opt,d/'latency.mlir',d/'scheduled.mlir',['--tritongpu-schedule-loops'])
        native(args.triton_opt,d/'scheduled.mlir',d/'buffered.mlir',['--tritongpu-test-pipeline-lower-loop'])
        native(args.triton_opt,d/'scheduled.mlir',d/'expanded.mlir',[f'--tritongpu-pipeline=num-stages={stages}','--canonicalize','--cse'])
        row={'shared_bytes':ker.metadata.shared,'tests':[]}
        if args.check:
            order=[2,0,3,1,7,5,4,6];idx=torch.tensor(order,device='cuda',dtype=torch.int32)
            for n in [0,1,2,3,5,8]:
                for seed in [11,31]:
                    torch.manual_seed(seed);a=torch.randint(-2,3,(32,256),device='cuda').half();b=torch.randint(-2,3,(256,32),device='cuda').half();out=torch.full((1040,),-777.,device='cuda',dtype=torch.float32)
                    ker[(1,1,1)](a,b,idx,out,n);torch.cuda.synchronize()
                    expected=torch.zeros((32,32),device='cuda',dtype=torch.float64)
                    for block in order[:n]:expected+=a[:,block*32:(block+1)*32].double()@b[block*32:(block+1)*32,:].double()
                    torch.testing.assert_close(out[:1024].reshape(32,32).double(),expected,atol=0,rtol=0);assert bool((out[1024:]==-777).all())
                    row['tests'].append({'tiles':n,'order':order[:n],'seed':seed,'exact':True,'guard_ok':True})
        report['cases'][f'stages{stages}']=row;print(stages,row['shared_bytes'],len(row['tests']),flush=True)
    if args.check:report['device']=torch.cuda.get_device_name()
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
