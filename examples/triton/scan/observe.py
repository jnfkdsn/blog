"""Native inclusive scan: contiguous/striped slots, warp carries and ordered tuples."""
import argparse,json,os,re,subprocess
from pathlib import Path
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout
from triton.experimental.gluon._runtime import GluonASTSource
from triton._C.libtriton import ir,nvidia
HERE=Path(__file__).resolve().parent

@gluon.jit
def add(a,b):return a+b

@gluon.jit
def prefix(x,out,n,L:gl.constexpr,B:gl.constexpr,REVERSE:gl.constexpr):
 i=gl.arange(0,B,layout=L)
 v=gl.load(x+i,i<n,other=0)
 s=gl.associative_scan(v,0,add,reverse=REVERSE)
 gl.store(out+i,s,i<n)

@gluon.jit
def compose(a_left,b_left,a_right,b_right):
 return a_right*a_left,a_right*b_left+b_right

@gluon.jit
def affine(a,b,oa,ob,n):
 i=gl.arange(0,256,layout=BlockedLayout([2],[32],[4],[0]))
 av=gl.load(a+i,i<n,other=1);bv=gl.load(b+i,i<n,other=0)
 sa,sb=gl.associative_scan((av,bv),0,compose)
 gl.store(oa+i,sa,i<n);gl.store(ob+i,sb,i<n)

@gluon.jit
def segmented_combine(v_left,h_left,v_right,h_right):
 return gl.where(h_right,v_right,v_left+v_right),h_left|h_right

@gluon.jit
def segmented(x,head,out,n):
 i=gl.arange(0,256,layout=BlockedLayout([2],[32],[4],[0]))
 v=gl.load(x+i,i<n,other=0);h=gl.load(head+i,i<n,other=0)!=0
 s,_=gl.associative_scan((v,h),0,segmented_combine)
 gl.store(out+i,s,i<n)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/scan');ap.add_argument('--check',action='store_true');ap.add_argument('--triton-opt',type=Path)
 ap.add_argument('--heads',nargs='*',type=int,default=[0,7,63,64,129]);ap.add_argument('--case',choices=['contiguous2','striped1','one_warp','reverse2','affine','segmented']);args=ap.parse_args()
 args.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/scan'))
 assert triton.__version__=='3.8.0'
 report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','gpu':args.check,'target':'sm_89','segment_heads':args.heads,'cases':{}}
 configs=[('contiguous2',2,4,256,False),('striped1',1,4,256,False),('one_warp',2,1,64,False),('reverse2',2,4,256,True),('affine',2,4,256,False),('segmented',2,4,256,False)]
 for name,spt,nw,block,reverse in configs:
  if args.case and args.case!=name:continue
  if name=='affine':src=GluonASTSource(affine,{'a':'*i32','b':'*i32','oa':'*i32','ob':'*i32','n':'i32'})
  elif name=='segmented':src=GluonASTSource(segmented,{'x':'*i32','head':'*i32','out':'*i32','n':'i32'})
  else:src=GluonASTSource(prefix,{'x':'*i32','out':'*i32','n':'i32','L':'constexpr','B':'constexpr','REVERSE':'constexpr'},constexprs={'L':BlockedLayout([spt],[32],[nw],[0]),'B':block,'REVERSE':reverse})
  k=triton.compile(src,target=GPUTarget('cuda',89,32),options={'num_warps':nw})
  dest=args.out/name;dest.mkdir(exist_ok=True)
  for ext in ['ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(k.asm[ext])
  ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx);m=ir.parse_mlir_module(str((dest/'kernel.ttgir').resolve()),ctx);m.context=ctx;(dest/'input.mlir').write_text(m.str_nodebug())
  if args.triton_opt:
   cmd=[str(args.triton_opt.resolve()),str(dest/'input.mlir'),'--allocate-shared-memory-nv=compute-capability=89 ptx-version=88','--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88','--reconcile-unrealized-casts','--verify-each']
   (dest/'lowered.mlir').write_text(subprocess.check_output(cmd,text=True))
  ptx=k.asm['ptx'];row={'spt':spt,'num_warps':nw,'block':block,'reverse':reverse,'shared_bytes':k.metadata.shared,'shuffle_up':[int(v) for v in re.findall(r'shfl.sync.up.b32\s+[^;]+?,\s*(\d+),',ptx)],'barriers':ptx.count('bar.sync'),'tests':[]}
  if args.check:
   import torch
   for n in sorted(set([0,1,7,min(63,block),min(65,block),block-1,block])):
    torch.manual_seed(71);x=torch.randint(-9,10,(n,),device='cuda',dtype=torch.int32)
    out=torch.full((n+16,),-777,device='cuda',dtype=torch.int32)
    if name=='affine':
     a=torch.randint(0,2,(n,),device='cuda',dtype=torch.int32);b=x.clone();oa=out.clone()
     if n>=2:a[:2]=torch.tensor([2,3],device='cuda');b[:2]=torch.tensor([1,4],device='cuda')
     k[(1,1,1)](a,b,oa,out,n)
     pa,pb=1,0;ra=[];rb=[]
     for ai,bi in zip(a.cpu().tolist(),b.cpu().tolist()):pa,pb=ai*pa,ai*pb+bi;ra.append(pa);rb.append(pb)
     torch.testing.assert_close(oa[:n],torch.tensor(ra,device='cuda',dtype=torch.int32),rtol=0,atol=0);assert bool((oa[n:]==-777).all());expected=rb
    elif name=='segmented':
     head=torch.zeros((n,),device='cuda',dtype=torch.int32)
     for i in args.heads:
      if 0<=i<n:head[i]=1
     k[(1,1,1)](x,head,out,n)
     cur=0;expected=[]
     for v,h in zip(x.cpu().tolist(),head.cpu().tolist()):cur=v if h else cur+v;expected.append(cur)
    else:
     k[(1,1,1)](x,out,n)
     expected=(torch.flip(torch.cumsum(torch.flip(x,[0]),0),[0]) if reverse else torch.cumsum(x,0)).cpu().tolist()
    torch.cuda.synchronize();torch.testing.assert_close(out[:n],torch.tensor(expected,device='cuda',dtype=torch.int32),rtol=0,atol=0);assert bool((out[n:]==-777).all())
    row['tests'].append({'n':n,'first_outputs':out[:min(n,10)].cpu().tolist(),'last_output':int(out[n-1]) if n else None})
  report['cases'][name]=row;print(name,{key:value for key,value in row.items() if key!='tests'})
 if args.check:report['device']=torch.cuda.get_device_name()
 (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
