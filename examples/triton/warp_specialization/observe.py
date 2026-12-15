"""Automatic warp specialization: partitions, cross-partition storage and completion."""
import argparse,importlib.util,json,os,re
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('helpers',HERE.parent/'software_pipeline/observe.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
@triton.jit
def gemm(a,b,c,K:tl.constexpr,WS:tl.constexpr):
    ad=tl.make_tensor_descriptor(a,[64,K],[K,1],[64,32])
    bd=tl.make_tensor_descriptor(b,[K,64],[64,1],[32,64])
    acc=tl.full((64,64),0,tl.float32)
    for k in tl.range(0,K,32,warp_specialize=WS):
        av=ad.load([0,k]);bv=bd.load([k,0])
        acc=tl.dot(av,bv,acc)
    pos=tl.arange(0,64)[:,None]*64+tl.arange(0,64)[None,:]
    tl.store(c+pos,acc)

def main():
 p=argparse.ArgumentParser();p.add_argument('--triton-opt',required=True,type=Path);p.add_argument('--out',type=Path,default=HERE.parent/'results/warp_specialization');p.add_argument('--stages',type=int,default=3);p.add_argument('--k',type=int,default=256);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/warp_specialization'));r={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','K':a.k,'stages':a.stages,'cases':{},'device_validation':False}
 for cap in [100]:
  for ws in [False,True]:
   name=f'sm{cap}_{"ws" if ws else "ordinary"}';d=a.out/name;d.mkdir(exist_ok=True)
   source=ASTSource(gemm,{'a':'*fp16','b':'*fp16','c':'*fp32','K':'constexpr','WS':'constexpr'},constexprs={'K':a.k,'WS':ws},attrs={(i,):[('tt.divisibility',16)] for i in range(3)})
   ker=triton.compile(source,target=GPUTarget('cuda',cap,32),options={'num_warps':4,'num_stages':a.stages})
   for ext in ['ttir','ttgir','llir','ptx']:(d/f'kernel.{ext}').write_text(ker.asm[ext])
   h.clean(d/'kernel.ttir',d/'ttir.mlir');h.clean(d/'kernel.ttgir',d/'ttgir.mlir')
   if cap==100:
    prefix=['--convert-triton-to-tritongpu=target=cuda:100 num-warps=4','--tritongpu-coalesce','--tritongpu-F32DotTC=emu-tf32=true','--triton-nvidia-gpu-plan-cta','--tritongpu-remove-layout-conversions','--tritongpu-optimize-thread-locality','--tritongpu-accelerate-matmul','--tritongpu-remove-layout-conversions','--tritongpu-optimize-dot-operands','--triton-nvidia-optimize-descriptor-encoding','--triton-loop-aware-cse','--tritongpu-fuse-nested-loops','--canonicalize','--triton-licm','--tritongpu-optimize-accumulator-init','--tritongpu-hoist-tmem-alloc','--tritongpu-promote-lhs-to-tmem',f'--tritongpu-assign-latencies=num-stages={a.stages}','--tritongpu-schedule-loops']
    h.native(a.triton_opt,d/'ttir.mlir',d/'before.mlir',prefix)
    h.native(a.triton_opt,d/'before.mlir',d/'partitioned.mlir',['--tritongpu-partition-scheduling'])
    h.native(a.triton_opt,d/'partitioned.mlir',d/'aref.mlir',['--nvws-hoist-tmem-store','--nvws-insert-aref','--nvws-insert-tmem-aref','--sccp','--cse'])
    h.native(a.triton_opt,d/'aref.mlir',d/'barriers.mlir',[f'--nvws-lower-aref=num-stages={a.stages}'])
    h.native(a.triton_opt,d/'barriers.mlir',d/'regions.mlir',['--tritongpu-partition-loops','--nvws-lower-warp-group','--tritongpu-schedule-loops'])
    h.native(a.triton_opt,d/'before.mlir',d/'automatic.mlir',[f'--tritongpu-automatic-warp-specialization=num-stages={a.stages}'])
    h.native(a.triton_opt,d/'automatic.mlir',d/'pipelined.mlir',[f'--tritongpu-pipeline=num-stages={a.stages}'])
    h.native(a.triton_opt,d/'pipelined.mlir',d/'optimized_warps.mlir',['--tritongpu-optimize-partition-warps'])
    h.native(a.triton_opt,d/'ttgir.mlir',d/'allocated_warps.mlir',['--tritongpu-allocate-warp-groups'])
   text=(d/'ttgir.mlir').read_text();r['cases'][name]={'shared':ker.metadata.shared,'tmem':getattr(ker.metadata,'tmem_size',None),'num_warps_metadata':ker.metadata.num_warps,'global_scratch_size':ker.metadata.global_scratch_size,'partition_warps':[int(x) for x in re.findall(r'partition\d+\([^\n]*?num_warps\((\d+)\)',text)],'warp_specialize_ops':text.count('ttg.warp_specialize'),'barrier_expect_count':text.count('ttng.barrier_expect'),'ptx_reqntid':next(x for x in ker.asm['ptx'].splitlines() if '.reqntid' in x)};print(name,r['cases'][name],flush=True)
 (a.out/'report.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
