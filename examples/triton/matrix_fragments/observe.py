"""Native MMA-v2 A/B/C ownership plus small full GPU programs."""
import argparse,itertools,json,os,re,subprocess
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
from triton._C.libtriton import ir,gluon_ir,nvidia
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout,SliceLayout,DotOperandLayout,NVMMADistributedLayout
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from triton.experimental.gluon._runtime import GluonASTSource
from triton.tools import LinearLayout
HERE=Path(__file__).resolve().parent

@gluon.jit
def matrix(a,b,c,m,n,k,BM:gl.constexpr,BN:gl.constexpr,BK:gl.constexpr,L:gl.constexpr,MMA:gl.constexpr):
 i=gl.arange(0,BM,layout=SliceLayout(1,L))
 j=gl.arange(0,BN,layout=SliceLayout(0,L))
 ka=gl.arange(0,BK,layout=SliceLayout(0,L))
 kb=gl.arange(0,BK,layout=SliceLayout(1,L))
 av=gl.load(a+i[:,None]*BK+ka[None,:],(i[:,None]<m)&(ka[None,:]<k),other=0)
 bv=gl.load(b+kb[:,None]*BN+j[None,:],(kb[:,None]<k)&(j[None,:]<n),other=0)
 aa=gl.convert_layout(av,DotOperandLayout(0,MMA,2))
 bb=gl.convert_layout(bv,DotOperandLayout(1,MMA,2))
 acc=gl.full((BM,BN),0,gl.float32,MMA)
 result=mma_v2(aa,bb,acc)
 out=gl.convert_layout(result,L)
 gl.store(c+i[:,None]*BN+j[None,:],out,(i[:,None]<m)&(j[None,:]<n))

def mapping(encoding,shape,builder):
 attr=encoding._to_ir(builder);native=builder.to_linear_layout(attr,shape)
 bases=[('register',native.reg_bases),('lane',native.lane_bases),('warp',native.warp_bases),('block',native.block_bases)]
 ll=LinearLayout.from_bases(bases,['dim0','dim1'],shape)
 entries=[]
 for coords in itertools.product(*(range(1<<len(v)) for _,v in bases)):
  pos=dict(zip([name for name,_ in bases],coords));entries.append({'owner':pos,'logical':ll.apply(pos)})
 return {'encoding':str(builder.get_distributed_ty(builder.get_half_ty(),shape,attr)), 'shape':shape,'bases':bases,'positions':entries}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/matrix_fragments');ap.add_argument('--check',action='store_true');ap.add_argument('--triton-opt',type=Path);ap.add_argument('--warp-grid',nargs=2,type=int,default=[2,2]);args=ap.parse_args()
 assert triton.__version__=='3.8.0';assert args.warp_grid in [[2,2],[1,4],[4,1]]
 args.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/matrix_fragments'))
 ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx);builder=gluon_ir.GluonOpBuilder(ctx)
 report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','gpu':args.check,'cases':{}}
 for name,shape,warps in [('instruction',[16,8,16],[1,1]),('program',[32,32,32],args.warp_grid)]:
  bm,bn,bk=shape;nw=warps[0]*warps[1];mma=NVMMADistributedLayout([2,0],warps,[16,8]);layout=BlockedLayout([1,4],[4,8],[nw,1],[1,0])
  dest=args.out/name;dest.mkdir(exist_ok=True)
  maps={label:mapping(enc,sh,builder) for label,enc,sh in [('A',DotOperandLayout(0,mma,2),[bm,bk]),('B',DotOperandLayout(1,mma,2),[bk,bn]),('C',mma,[bm,bn])]}
  # Accumulator element type is FP32; layout mappings are independent of that display type.
  maps['C']['encoding']=str(builder.get_distributed_ty(builder.get_float_ty(),[bm,bn],mma._to_ir(builder)))
  (dest/'maps.json').write_text(json.dumps(maps,indent=2)+'\n')
  sig={'a':'*fp16','b':'*fp16','c':'*fp32','m':'i32','n':'i32','k':'i32',**{v:'constexpr' for v in ['BM','BN','BK','L','MMA']}}
  kernel=triton.compile(GluonASTSource(matrix,sig,constexprs={'BM':bm,'BN':bn,'BK':bk,'L':layout,'MMA':mma}),target=GPUTarget('cuda',89,32),options={'num_warps':nw})
  for ext in ['ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(kernel.asm[ext])
  mod=ir.parse_mlir_module(str((dest/'kernel.ttgir').resolve()),ctx);mod.context=ctx;(dest/'input.mlir').write_text(mod.str_nodebug())
  if args.triton_opt:
   cmd=[str(args.triton_opt.resolve()),str(dest/'input.mlir'),'--allocate-shared-memory-nv=compute-capability=89 ptx-version=88','--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88','--reconcile-unrealized-casts','--verify-each']
   r=subprocess.run(cmd,capture_output=True,text=True,check=True);(dest/'lowered.mlir').write_text(r.stdout);(dest/'lowering.log.txt').write_text(r.stderr)
  ptx=kernel.asm['ptx'];entry={'shape':shape,'warps_per_cta':warps,'shared_bytes':kernel.metadata.shared,'mma_instructions':re.findall(r'\bmma.sync[\w.]+',ptx),'matrix_loads':re.findall(r'\bldmatrix[\w.]+',ptx),'tests':[]}
  if args.check:
   import torch
   for m,n,k in [(bm,bn,bk),(bm-3,bn-3,bk-3),(1,1,1),(bm,bn,0),(0,bn,bk)]:
    for kind in ['random','coordinate']:
     torch.manual_seed(21)
     if kind=='random':a=torch.randint(-3,4,(bm,bk),device='cuda').half();b=torch.randint(-3,4,(bk,bn),device='cuda').half()
     else:a=(torch.arange(bm*bk,device='cuda').reshape(bm,bk)%7-3).half();b=(torch.arange(bk*bn,device='cuda').reshape(bk,bn)%5-2).half()
     c=torch.full((bm*bn+16,),-777.0,device='cuda');kernel[(1,1,1)](a,b,c,m,n,k);torch.cuda.synchronize()
     ref=a[:m,:k].double()@b[:k,:n].double();view=c[:bm*bn].reshape(bm,bn)
     torch.testing.assert_close(view[:m,:n].double(),ref,atol=0,rtol=0)
     mask=(torch.arange(bm,device='cuda')[:,None]>=m)|(torch.arange(bn,device='cuda')[None,:]>=n)
     assert bool((view[mask]==-777).all()) and bool((c[bm*bn:]==-777).all())
     entry['tests'].append({'m':m,'n':n,'k':k,'input':kind,'exact':True,'guard_ok':True})
  report['cases'][name]=entry;print(name,{k:v for k,v in entry.items() if k!='tests'})
 if args.check:report['device']=torch.cuda.get_device_name()
 (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
