"""Function selection, contraction and libdevice FTZ as separate decisions."""
import argparse,json,math,os,re
from pathlib import Path
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton._C.libtriton import ir,nvidia
HERE=Path(__file__).resolve().parent

@triton.jit
def unary(x,out,n,KIND:tl.constexpr):
 i=tl.arange(0,128);v=tl.load(x+i,i<n,other=0)
 if KIND==0:y=tl.exp(v)
 elif KIND==1:y=libdevice.exp(v)
 elif KIND==2:y=tl.exp(v)-1.
 elif KIND==3:y=libdevice.expm1(v)
 else:y=libdevice.sqrt_rn(v)
 tl.store(out+i,y,i<n)

@triton.jit
def multiply_add(a,b,c,out,n,EXPLICIT:tl.constexpr):
 i=tl.arange(0,128);av=tl.load(a+i,i<n,other=0);bv=tl.load(b+i,i<n,other=0);cv=tl.load(c+i,i<n,other=0)
 if EXPLICIT:y=tl.fma(av,bv,cv)
 else:y=av*bv+cv
 tl.store(out+i,y,i<n)

def encode(v):
 if math.isnan(v):return 'nan'
 if math.isinf(v):return '+inf' if v>0 else '-inf'
 return v

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/math_functions');ap.add_argument('--check',action='store_true');ap.add_argument('--tiny',type=float,default=1e-8);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/math_functions'));assert triton.__version__=='3.8.0'
 configs=[('exp_fast',0,True,False),('exp_library',1,True,False),('exp_sub_one',2,True,False),('expm1_library',3,True,False),('sqrt_ftz',4,True,False),('sqrt_keep',4,False,False),('contract_on',5,True,True),('contract_off',5,True,False),('explicit_fma',6,True,False)]
 report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','gpu':args.check,'tiny':args.tiny,'cases':{}}
 for name,kind,ftz,fuse in configs:
  if kind<5:src=ASTSource(unary,{'x':'*fp32','out':'*fp32','n':'i32','KIND':'constexpr'},constexprs={'KIND':kind})
  else:src=ASTSource(multiply_add,{'a':'*fp32','b':'*fp32','c':'*fp32','out':'*fp32','n':'i32','EXPLICIT':'constexpr'},constexprs={'EXPLICIT':kind==6})
  options={'num_warps':4,'enable_reflect_ftz':ftz,'enable_fp_fusion':fuse}
  k=triton.compile(src,target=GPUTarget('cuda',89,32),options=options);dest=args.out/name;dest.mkdir(exist_ok=True)
  for ext in ['ttir','ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(k.asm[ext])
  ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx)
  m=ir.parse_mlir_module(str((dest/'kernel.ttir').resolve()),ctx);m.context=ctx;(dest/'input.mlir').write_text(m.str_nodebug())
  lines=[line.strip() for line in k.asm['ptx'].splitlines() if re.match(r'\s*(?:ex2\.|sqrt\.|fma\.|mul\.|add\.|sub\.)',line)]
  row={'options':options,'math_ptx':lines,'tests':[]}
  if args.check:
   import torch
   if kind<=1:values=[-100.,-90.,-1.,-args.tiny,0.,args.tiny,1.,80.,90.]
   elif kind<=3:values=[-1.,-args.tiny,0.,args.tiny,1.]
   else:values=[2.**-149,2.**-140,2.**-126,1.,4.]
   if kind<5:
    x=torch.tensor(values,device='cuda',dtype=torch.float32);actual=x.cpu().tolist();out=torch.full((len(values)+16,),-777.,device='cuda')
    k[(1,1,1)](x,out,len(values));torch.cuda.synchronize();fn=math.exp if kind<=1 else math.expm1 if kind<=3 else math.sqrt
    refs=[fn(v) for v in actual];gpu=out[:len(values)].cpu().tolist()
    assert bool((out[len(values):]==-777).all())
    for v,g,r in zip(actual,gpu,refs):row['tests'].append({'input':v,'result':encode(g),'fp64_reference':r,'absolute_error':abs(g-r) if math.isfinite(g) else None})
    if kind==4:
     assert gpu[2:]==[2.**-63,1.,2.]
     if ftz:assert gpu[:2]==[0.,0.]
     else:assert gpu[0]>0 and gpu[1]==2.**-70
    if kind==3:
     assert all(abs(g-r)<=2e-7*abs(r)+2.**-149 for g,r in zip(gpu,refs))
   else:
    a=torch.tensor([1.+2.**-23,2.,-3.],device='cuda');b=torch.tensor([1.-2.**-23,3.,4.],device='cuda');c=torch.tensor([-1.,4.,2.],device='cuda');out=torch.full((19,),-777.,device='cuda')
    k[(1,1,1)](a,b,c,out,3);torch.cuda.synchronize();gpu=out[:3].cpu().tolist();expected=[-2.**-46 if fuse or kind==6 else 0.,10.,-10.];assert gpu==expected and bool((out[3:]==-777).all())
    row['tests']=[{'result':v,'expected':e} for v,e in zip(gpu,expected)]
  report['cases'][name]=row;print(name,lines[:3],row['tests'][:2])
 if args.check:report['device']=torch.cuda.get_device_name()
 (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
