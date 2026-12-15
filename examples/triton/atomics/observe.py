"""Atomic update versus message publication: native attributes and bounded GPU checks."""
import argparse,json,os,re
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton._C.libtriton import ir,nvidia
HERE=Path(__file__).resolve().parent

@triton.jit
def tickets(counter,out,n,KEEP:tl.constexpr,SEM:tl.constexpr,SCOPE:tl.constexpr):
 pid=tl.program_id(0)
 old=tl.atomic_add(counter,1,mask=pid<n,sem=SEM,scope=SCOPE)
 if KEEP:tl.store(out+pid,old,pid<n)

@triton.jit
def publish_once(data,ready,out,VALUE:tl.constexpr,PRODUCER:tl.constexpr):
 pid=tl.program_id(0)
 if pid==PRODUCER:
  tl.store(data,VALUE)
  tl.atomic_xchg(ready,1,sem='release',scope='gpu')
  tl.store(out+pid,-2)
 else:
  seen=tl.atomic_cas(ready,1,1,sem='acquire',scope='gpu')
  if seen==1:
   value=tl.load(data)
   tl.store(out+pid,value)
  else:tl.store(out+pid,-1)

def save(dest,k):
 dest.mkdir(parents=True,exist_ok=True)
 for ext in ['ttir','ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(k.asm[ext])
 ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx)
 for ext in ['ttir','ttgir']:
  m=ir.parse_mlir_module(str((dest/f'kernel.{ext}').resolve()),ctx);m.context=ctx;(dest/f'{ext}.mlir').write_text(m.str_nodebug())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/atomics');ap.add_argument('--check',action='store_true');ap.add_argument('--initial',type=int,default=0);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/atomics'));assert triton.__version__=='3.8.0'
 report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','gpu':args.check,'initial':args.initial,'cases':{}}
 for name,keep,sem,scope in [('tickets',True,'relaxed','gpu'),('count_only',False,'relaxed','gpu'),('cta_scope',True,'relaxed','cta'),('acq_rel',True,'acq_rel','gpu')]:
  src=ASTSource(tickets,{'counter':'*i32','out':'*i32','n':'i32','KEEP':'constexpr','SEM':'constexpr','SCOPE':'constexpr'},constexprs={'KEEP':keep,'SEM':sem,'SCOPE':scope})
  k=triton.compile(src,target=GPUTarget('cuda',89,32),options={'num_warps':4});save(args.out/name,k)
  row={'sem':sem,'scope':scope,'return_used':keep,'shared_bytes':k.metadata.shared,'barriers':k.asm['ptx'].count('bar.sync'),'ptx_atomics':re.findall(r'\b(?:atom|red)\.[\w.]+',k.asm['ptx']),'tests':[]}
  if args.check:
   import torch
   for n in ([1] if scope=='cta' else [0,1,17,128]):
    for repeat in range(10):
     counter=torch.full((),args.initial,device='cuda',dtype=torch.int32);out=torch.full((n+16,),-777,device='cuda',dtype=torch.int32)
     k[(max(n,1),1,1)](counter,out,n);torch.cuda.synchronize();assert int(counter)==args.initial+n
     if keep:torch.testing.assert_close(torch.sort(out[:n]).values,torch.arange(n,device='cuda',dtype=torch.int32)+args.initial,rtol=0,atol=0)
     else:assert bool((out==-777).all())
     assert bool((out[n:]==-777).all())
    row['tests'].append({'n':n,'repeats':10,'final_counter':args.initial+n,'tickets_form_permutation':keep})
  report['cases'][name]=row;print(name,row['ptx_atomics'])
 for producer in [0,63,-1]:
  src=ASTSource(publish_once,{'data':'*i32','ready':'*i32','out':'*i32','VALUE':'constexpr','PRODUCER':'constexpr'},constexprs={'VALUE':37,'PRODUCER':producer})
  k=triton.compile(src,target=GPUTarget('cuda',89,32),options={'num_warps':4});name=f'publication_{producer}' if producer>=0 else 'publication_before_read';save(args.out/name,k)
  tests=[]
  if producer==0:producer_kernel=k
  if args.check:
   for repeat in range(30):
    data=torch.full((),-999,device='cuda',dtype=torch.int32);ready=torch.zeros((),device='cuda',dtype=torch.int32);out=torch.full((80,),-777,device='cuda',dtype=torch.int32)
    if producer==-1:producer_kernel[(1,1,1)](data,ready,out)
    k[(64,1,1)](data,ready,out);torch.cuda.synchronize()
    vals=out[:64].cpu().tolist()
    if producer>=0:assert vals[producer]==-2
    else:assert vals==[37]*64
    assert all(v in [37,-1] for i,v in enumerate(vals) if i!=producer)
    assert int(data)==37 and int(ready)==1 and bool((out[64:]==-777).all())
    tests.append({'received':vals.count(37),'not_ready':vals.count(-1)})
  report['cases'][name]={'producer':producer,'mode':'same_kernel_one_attempt' if producer>=0 else 'producer_kernel_then_consumers_same_stream','ptx_atomics':re.findall(r'\b(?:atom|red)\.[\w.]+',k.asm['ptx']),'tests':tests}
  print(name,report['cases'][name]['ptx_atomics'])
 if args.check:report['device']=torch.cuda.get_device_name()
 (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
