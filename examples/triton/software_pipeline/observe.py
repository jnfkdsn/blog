"""GEMM loop: inspect scheduling, buffer construction, expansion and execution."""
import argparse,json,os,re,subprocess
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton._C.libtriton import ir,nvidia
HERE=Path(__file__).resolve().parent
@triton.jit
def tiles(a,b,c,tiles_count,BN:tl.constexpr):
    i=tl.arange(0,32);j=tl.arange(0,BN);r=tl.arange(0,32)
    acc=tl.full((32,BN),0,tl.float32)
    for t in range(tiles_count):
        k=t*32+r
        av=tl.load(a+i[:,None]*256+k[None,:])
        bv=tl.load(b+k[:,None]*BN+j[None,:])
        acc=tl.dot(av,bv,acc)
    tl.store(c+i[:,None]*BN+j[None,:],acc)
def clean(source,dest):
    ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx)
    mod=ir.parse_mlir_module(str(source.resolve()),ctx);mod.context=ctx;dest.write_text(mod.str_nodebug())
def native(opt,src,dest,flags):
    p=subprocess.run([str(opt.resolve()),str(src.resolve()),*flags,'--verify-each'],capture_output=True,text=True)
    dest.with_suffix('.log.txt').write_text(p.stderr)
    if p.returncode:raise RuntimeError(p.stderr)
    dest.write_text(p.stdout)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--triton-opt',required=True,type=Path)
    ap.add_argument('--out',type=Path,default=HERE.parent/'results/software_pipeline')
    ap.add_argument('--check',action='store_true');ap.add_argument('--stages',nargs='+',type=int,default=[1,2,3,4]);ap.add_argument('--bn',type=int,default=32);ap.add_argument('--alignment',type=int,choices=[1,16],default=16)
    args=ap.parse_args();assert triton.__version__=='3.8.0' and args.bn in [32,64]
    args.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/software_pipeline'))
    if args.check:import torch
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','gpu':args.check,'BN':args.bn,'alignment':args.alignment,'cases':{}}
    for stages in args.stages:
        d=args.out/f'stages{stages}';d.mkdir(exist_ok=True)
        signature={'a':'*fp16','b':'*fp16','c':'*fp32','tiles_count':'i32','BN':'constexpr'}
        ker=triton.compile(ASTSource(tiles,signature,constexprs={'BN':args.bn},attrs={(i,): [('tt.divisibility',args.alignment)] for i in range(3)}),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':stages})
        for ext in ['ttir','ttgir','llir','ptx']:(d/f'kernel.{ext}').write_text(ker.asm[ext])
        clean(d/'kernel.ttir',d/'ttir.mlir');clean(d/'kernel.ttgir',d/'ttgir.mlir')
        prefix=['--convert-triton-to-tritongpu=target=cuda:89 num-warps=4','--tritongpu-coalesce','--tritongpu-F32DotTC=emu-tf32=true','--triton-nvidia-gpu-plan-cta','--tritongpu-remove-layout-conversions','--tritongpu-optimize-thread-locality','--tritongpu-accelerate-matmul','--tritongpu-remove-layout-conversions','--tritongpu-optimize-dot-operands','--triton-loop-aware-cse','--tritongpu-fuse-nested-loops','--canonicalize','--triton-licm','--canonicalize','--tritongpu-combine-tensor-select-and-if']
        native(args.triton_opt,d/'ttir.mlir',d/'before.mlir',prefix)
        native(args.triton_opt,d/'before.mlir',d/'latency.mlir',[f'--tritongpu-assign-latencies=num-stages={stages}'])
        native(args.triton_opt,d/'latency.mlir',d/'scheduled.mlir',['--tritongpu-schedule-loops'])
        native(args.triton_opt,d/'scheduled.mlir',d/'buffered.mlir',['--tritongpu-test-pipeline-lower-loop'])
        native(args.triton_opt,d/'scheduled.mlir',d/'expanded.mlir',[f'--tritongpu-pipeline=num-stages={stages}','--canonicalize','--cse'])
        native(args.triton_opt,d/'ttgir.mlir',d/'allocated.mlir',['--allocate-shared-memory-nv=compute-capability=89 ptx-version=88'])
        native(args.triton_opt,d/'allocated.mlir',d/'lowered.mlir',['--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88','--reconcile-unrealized-casts'])
        ptx=ker.asm['ptx'];row={'shared_bytes':ker.metadata.shared,'async_copy_count':len(re.findall(r'cp.async.c[ag]',ptx)),'wait_groups':re.findall(r'cp.async.wait_group\s+(\d+)',ptx),'tests':[]}
        if args.check:
            for k in [0,1,31,32,33,64,65,128,255,256]:
                for seed in [11,31]:
                    torch.manual_seed(seed)
                    a=torch.randint(-2,3,(32,256),device='cuda').half();b=torch.randint(-2,3,(256,args.bn),device='cuda').half();a[:,k:]=0;b[k:,:]=0
                    out=torch.full((32*args.bn+16,),-777.,device='cuda',dtype=torch.float32)
                    ker[(1,1,1)](a,b,out,triton.cdiv(k,32));torch.cuda.synchronize()
                    torch.testing.assert_close(out[:32*args.bn].reshape(32,args.bn).double(),a[:,:k].double()@b[:k,:].double(),atol=0,rtol=0)
                    assert bool((out[32*args.bn:]==-777).all())
                    row['tests'].append({'K':k,'tiles':triton.cdiv(k,32),'seed':seed,'exact':True,'guard_ok':True})
        report['cases'][f'stages{stages}']=row;print(stages,row['shared_bytes'],row['async_copy_count'],row['wait_groups'],len(row['tests']),flush=True)
    if 3 in args.stages and args.alignment==16:
        d=args.out/'later_cluster';d.mkdir(exist_ok=True)
        s=(args.out/'stages3/scheduled.mlir').read_text()
        old='loop.cluster = 0 : i32, loop.stage = 2 : i32'
        assert old in s
        (d/'scheduled.mlir').write_text(s.replace(old,'loop.cluster = 3 : i32, loop.stage = 2 : i32'))
        native(args.triton_opt,d/'scheduled.mlir',d/'buffered.mlir',['--tritongpu-test-pipeline-lower-loop'])
        (d/'report.json').write_text(json.dumps({'change':'consumer cluster 0 -> 3, stages unchanged','native_verifier':True,'gpu':False},indent=2)+'\n')
    if args.check:report['device']=torch.cuda.get_device_name()
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
