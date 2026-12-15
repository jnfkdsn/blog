"""Controlled two-dimensional reductions: axis, layout, combine and native IR."""
import argparse,json,os,re,subprocess
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout,SliceLayout,DistributedLinearLayout
from triton.experimental.gluon._runtime import GluonASTSource
from triton._C.libtriton import ir,nvidia
HERE=Path(__file__).resolve().parent

@gluon.jit
def reduce_matrix(x,out,rows,cols,L:gl.constexpr,AXIS:gl.constexpr):
 i=gl.arange(0,4,layout=SliceLayout(1,L))
 j=gl.arange(0,32,layout=SliceLayout(0,L))
 v=gl.load(x+i[:,None]*32+j[None,:],(i[:,None]<rows)&(j[None,:]<cols),other=0)
 s=gl.sum(v,AXIS)
 if AXIS==1:
  gl.store(out+i,s,i<rows)
 else:
  gl.store(out+j,s,j<cols)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/reduction');ap.add_argument('--check',action='store_true');ap.add_argument('--triton-opt',type=Path);args=ap.parse_args()
 args.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/reduction'))
 assert triton.__version__=='3.8.0'
 configs=[('rows_warp',BlockedLayout([1,1],[1,32],[4,1],[1,0]),1,'fp32'),('rows_split',BlockedLayout([1,1],[4,8],[1,4],[1,0]),1,'fp32'),('columns',BlockedLayout([1,1],[4,8],[1,4],[1,0]),0,'fp32'),('rows_local4',BlockedLayout([1,4],[4,8],[1,4],[1,0]),1,'fp32'),('rows_integer',BlockedLayout([1,1],[1,32],[4,1],[1,0]),1,'i32'),('rows_partition_integer',BlockedLayout([1,1],[4,8],[1,4],[1,0]),1,'i32')]
 configs.append(('rows_interleaved',DistributedLinearLayout([],[[0,1],[1,0],[0,2],[2,0],[0,4]],[[0,8],[0,16]],[],[4,32]),1,'fp32'))
 report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','gpu':args.check,'cases':{}}
 for name,layout,axis,dtype in configs:
  dest=args.out/name;dest.mkdir(exist_ok=True)
  k=triton.compile(GluonASTSource(reduce_matrix,{'x':'*'+dtype,'out':'*'+dtype,'rows':'i32','cols':'i32','L':'constexpr','AXIS':'constexpr'},constexprs={'L':layout,'AXIS':axis}),target=GPUTarget('cuda',89,32),options={'num_warps':4})
  for ext in ['ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(k.asm[ext])
  ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx);m=ir.parse_mlir_module(str((dest/'kernel.ttgir').resolve()),ctx);m.context=ctx
  (dest/'input.mlir').write_text(m.str_nodebug())
  if args.triton_opt:
   cmd=[str(args.triton_opt.resolve()),str(dest/'input.mlir'),'--allocate-shared-memory-nv=compute-capability=89 ptx-version=88','--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88','--reconcile-unrealized-casts','--verify-each']
   (dest/'lowered.mlir').write_text(subprocess.check_output(cmd,text=True))
  ptx=k.asm['ptx'];rows={'axis':axis,'dtype':dtype,'shared_bytes':k.metadata.shared,'shuffle_distances':[int(v) for v in re.findall(r'shfl.sync.bfly.b32\s+[^;]+?,\s*(\d+),\s*31,',ptx)],'barriers':ptx.count('bar.sync'),'redux':re.findall(r'redux.sync.[\w.]+',ptx),'tests':[]}
  if args.check:
   import torch
   for nr,nc in [(4,32),(3,17),(1,1),(0,0),(4,0)]:
    for kind in ['ramp','random']:
     torch.manual_seed(19);x=(torch.arange(128,device='cuda').reshape(4,32) if kind=='ramp' else torch.randint(-15,16,(4,32),device='cuda')).to(torch.int32 if dtype=='i32' else torch.float32)
     n=nr if axis==1 else nc
     out=torch.full((n+16,),-777,device='cuda',dtype=x.dtype)
     k[(1,1,1)](x,out,nr,nc);torch.cuda.synchronize()
     expected=x[:nr,:nc].sum(axis).to(x.dtype)
     torch.testing.assert_close(out[:n],expected,rtol=0,atol=0);assert bool((out[n:]==-777).all())
     rows['tests'].append({'rows':nr,'cols':nc,'input':kind,'result':out[:n].cpu().tolist()})
  report['cases'][name]=rows;print(name,{key:value for key,value in rows.items() if key!='tests'})
 if args.check:report['device']=torch.cuda.get_device_name()
 (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
