"""Same descriptor GEMM through MMA v2, Hopper WGMMA and Blackwell TMEM."""
import argparse,importlib.util,json,os,re
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('helpers',HERE.parent/'software_pipeline/observe.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)

@triton.jit
def gemm(a,b,c,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,SCALE:tl.constexpr):
    ad=tl.make_tensor_descriptor(a,[BM,K],[K,1],[BM,32])
    bd=tl.make_tensor_descriptor(b,[K,BN],[BN,1],[32,BN])
    acc=tl.full((BM,BN),0,tl.float32)
    for k in range(0,K,32):
        av=ad.load([0,k]);bv=bd.load([k,0])
        acc=tl.dot(av,bv,acc)
        if SCALE:
            acc=acc*0.5
    pos=tl.arange(0,BM)[:,None]*BN+tl.arange(0,BN)[None,:]
    tl.store(c+pos,acc)

def compile_one(cap,bm,bn,k,stages,scale=False):
    return triton.compile(ASTSource(gemm,{'a':'*fp16','b':'*fp16','c':'*fp32','K':'constexpr','BM':'constexpr','BN':'constexpr','SCALE':'constexpr'},constexprs={'K':k,'BM':bm,'BN':bn,'SCALE':scale},attrs={(i,):[('tt.divisibility',16)] for i in range(3)}),target=GPUTarget('cuda',cap,32),options={'num_warps':4,'num_stages':stages})

def main():
    p=argparse.ArgumentParser();p.add_argument('--triton-opt',required=True,type=Path);p.add_argument('--out',type=Path,default=HERE.parent/'results/modern_matrix');p.add_argument('--bm',type=int,default=64);p.add_argument('--bn',type=int,default=64);p.add_argument('--check',action='store_true');p.add_argument('--scale',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/modern_matrix'))
    r={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','tile':[a.bm,a.bn,32],'cases':{},'gpu':[]}
    for cap in [89,90,100,120]:
      for stages in ([1,3] if cap in [90,100] else [1]):
        name=f'sm{cap}_s{stages}';d=a.out/name;d.mkdir(exist_ok=True);ker=compile_one(cap,a.bm,a.bn,128,stages,a.scale)
        for ext in ['ttir','ttgir','llir','ptx']:(d/f'kernel.{ext}').write_text(ker.asm[ext])
        h.clean(d/'kernel.ttir',d/'ttir.mlir');h.clean(d/'kernel.ttgir',d/'ttgir.mlir')
        flags=[f'--convert-triton-to-tritongpu=target=cuda:{cap} num-warps=4','--tritongpu-coalesce','--tritongpu-F32DotTC=emu-tf32=true','--triton-nvidia-gpu-plan-cta','--tritongpu-remove-layout-conversions','--tritongpu-optimize-thread-locality']
        h.native(a.triton_opt,d/'ttir.mlir',d/'before_mma.mlir',flags)
        h.native(a.triton_opt,d/'before_mma.mlir',d/'mma.mlir',['--tritongpu-accelerate-matmul'])
        h.native(a.triton_opt,d/'mma.mlir',d/'prepared.mlir',['--tritongpu-remove-layout-conversions','--tritongpu-optimize-dot-operands','--triton-nvidia-optimize-descriptor-encoding','--triton-loop-aware-cse','--tritongpu-fuse-nested-loops','--canonicalize','--triton-licm'])
        if cap==100:
          h.native(a.triton_opt,d/'prepared.mlir',d/'init.mlir',['--tritongpu-optimize-accumulator-init'])
          h.native(a.triton_opt,d/'init.mlir',d/'hoisted.mlir',['--tritongpu-hoist-tmem-alloc'])
        ptx=ker.asm['ptx'];r['cases'][name]={'shared':ker.metadata.shared,'tmem':getattr(ker.metadata,'tmem_size',None),'global_scratch_size':ker.metadata.global_scratch_size,'target':next(x for x in ptx.splitlines() if x.startswith('.target')),'instructions':[x.strip() for x in ptx.splitlines() if any(s in x for s in ['mma.sync','wgmma.','tcgen05.','mbarrier.try_wait','cp.async.bulk.tensor'])]};print(name,r['cases'][name]['shared'],flush=True)
    if a.check:
      import torch
      r['device']=torch.cuda.get_device_name()
      for k in [32,64,128,160]:
       for seed in [11,31]:
        torch.manual_seed(seed);x=torch.randint(-2,3,(a.bm,k),device='cuda').half();y=torch.randint(-2,3,(k,a.bn),device='cuda').half();out=torch.full((a.bm*a.bn+16,),-777.,device='cuda');ker=compile_one(89,a.bm,a.bn,k,1,a.scale);ker[(1,1,1)](x,y,out);torch.cuda.synchronize();ref=torch.zeros((a.bm,a.bn),device='cuda',dtype=torch.float64)
        for start in range(0,k,32):
            ref=ref+x[:,start:start+32].double()@y[start:start+32].double()
            if a.scale:ref=ref*0.5
        torch.testing.assert_close(out[:a.bm*a.bn].reshape(a.bm,a.bn).double(),ref,atol=0,rtol=0);assert bool((out[a.bm*a.bn:]==-777).all());r['gpu'].append({'K':k,'seed':seed,'exact':True,'guard_ok':True})
    (a.out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
