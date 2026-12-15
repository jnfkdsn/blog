"""Storage dtype / dot mode / accumulation / output rounding and grouped scales."""
import argparse,json,os,re,subprocess,math
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton._C.libtriton import ir,nvidia
HERE=Path(__file__).resolve().parent

@triton.jit
def dot(a,b,c,PREC:tl.constexpr):
 i=tl.arange(0,16);j=tl.arange(0,16);k=tl.arange(0,32)
 av=tl.load(a+i[:,None]*32+k[None,:])
 bv=tl.load(b+k[:,None]*16+j[None,:])
 out=tl.dot(av,bv,input_precision=PREC,out_dtype=tl.float32)
 tl.store(c+i[:,None]*16+j[None,:],out)

@triton.jit
def scaled(a,b,sa,sb,c):
 i=tl.arange(0,16);j=tl.arange(0,16);k=tl.arange(0,64);g=tl.arange(0,2)
 av=tl.load(a+i[:,None]*64+k[None,:]);bv=tl.load(b+k[:,None]*16+j[None,:])
 ascale=tl.load(sa+i[:,None]*2+g[None,:]);bscale=tl.load(sb+j[:,None]*2+g[None,:])
 out=tl.dot_scaled(av,ascale,'e4m3',bv,bscale,'e4m3')
 tl.store(c+i[:,None]*16+j[None,:],out)

def save(k,dest,opt):
 dest.mkdir(parents=True,exist_ok=True)
 for ext in ['ttir','ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(k.asm[ext])
 ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx)
 for ext in ['ttir','ttgir']:
  m=ir.parse_mlir_module(str((dest/f'kernel.{ext}').resolve()),ctx);m.context=ctx
  (dest/f'{ext}.mlir').write_text(m.str_nodebug())
 if opt:
  cmd=[str(opt.resolve()),str(dest/'ttir.mlir'),'--convert-triton-to-tritongpu=target=cuda:89 num-warps=4','--verify-each']
  r=subprocess.run(cmd,capture_output=True,text=True,check=True);(dest/'before.mlir').write_text(r.stdout)
  cmd=[str(opt.resolve()),str(dest/'before.mlir'),'--tritongpu-F32DotTC=emu-tf32=true','--verify-each']
  r=subprocess.run(cmd,capture_output=True,text=True,check=True);(dest/'after.mlir').write_text(r.stdout)
 ptx=k.asm['ptx']
 return {'shared_bytes':k.metadata.shared,'mma':re.findall(r'\bmma.sync[\w.]+',ptx),'scalar_fma_count':len(re.findall(r'\bfma.rn.f32',ptx)),'tests':[]}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/mixed_precision');ap.add_argument('--check',action='store_true');ap.add_argument('--triton-opt',type=Path);ap.add_argument('--delta',type=float,default=2**-12);args=ap.parse_args()
 assert triton.__version__=='3.8.0';args.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/mixed_precision'))
 configs=[('ieee','fp32','ieee','fp32'),('tf32','fp32','tf32','fp32'),('tf32x3','fp32','tf32x3','fp32'),('bf16x3','fp32','bf16x3','fp32'),('bf16x6','fp32','bf16x6','fp32'),('fp16','fp16','ieee','fp32'),('bf16','bf16','ieee','fp32'),('fp8','fp8e4nv','ieee','fp32'),('output_fp16','fp32','ieee','fp16')]
 report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','delta':args.delta,'gpu':args.check,'cases':{}}
 if args.check:
  import torch
  dtypes={'fp32':torch.float32,'fp16':torch.float16,'bf16':torch.bfloat16,'fp8e4nv':torch.float8_e4m3fn}
 for name,dtype,prec,outtype in configs:
  k=triton.compile(ASTSource(dot,{'a':'*'+dtype,'b':'*'+dtype,'c':'*'+outtype,'PREC':'constexpr'},constexprs={'PREC':prec}),target=GPUTarget('cuda',89,32),options={'num_warps':4,'enable_fp_fusion':False})
  row=save(k,args.out/name,args.triton_opt);row.update(storage=dtype,mode=prec,output=outtype)
  if args.check:
   for kind in ['identity','cancellation','random']:
    torch.manual_seed(29)
    if kind=='random':a=torch.randn((16,32),device='cuda');b=torch.randn((32,16),device='cuda')
    elif kind=='identity':a=torch.zeros((16,32),device='cuda');a[:,:16]=torch.eye(16,device='cuda')*(1+args.delta);b=torch.zeros((32,16),device='cuda');b[:16]=torch.eye(16,device='cuda')
    else:a=torch.zeros((16,32),device='cuda');a[:,0]=1+args.delta;a[:,1]=-1;b=torch.zeros((32,16),device='cuda');b[:2]=1
    stored_a=a.to(dtypes[dtype]);stored_b=b.to(dtypes[dtype]);out=torch.full((272,),-777,device='cuda',dtype=dtypes[outtype])
    k[(1,1,1)](stored_a,stored_b,out);torch.cuda.synchronize();actual=out[:256].reshape(16,16).double()
    ref_original=a.double()@b.double();ref_stored=stored_a.float().double()@stored_b.float().double()
    assert bool(torch.isfinite(actual).all()) and bool((out[256:]==-777).all())
    if prec=='ieee' and outtype=='fp32' and dtype!='fp8e4nv':
     torch.testing.assert_close(actual,ref_stored,atol=2e-5,rtol=3e-5)
    magnitude=(stored_a.float().double().abs()@stored_b.float().double().abs()).max()
    assert float((actual-ref_stored).abs().max()) <= 0.01*float(magnitude)+1e-6
    row['tests'].append({'input':kind,'actual00':actual[0,0].item(),'reference_original00':ref_original[0,0].item(),'reference_stored00':ref_stored[0,0].item(),'max_error_original':float((actual-ref_original).abs().max()),'max_error_stored':float((actual-ref_stored).abs().max()),'guard_ok':True})
  report['cases'][name]=row;print(name,'mma',len(row['mma']),'fma',row['scalar_fma_count'])
 k=triton.compile(ASTSource(scaled,{'a':'*fp8e4nv','b':'*fp8e4nv','sa':'*u8','sb':'*u8','c':'*fp32'}),target=GPUTarget('cuda',89,32),options={'num_warps':4})
 row=save(k,args.out/'scaled',args.triton_opt)
 if args.check:
  for ea,eb,values in [([127,128],[127,129],False),([128,127],[126,128],False),([127,128],[127,129],True)]:
   qa=torch.ones((16,64),device='cuda');qb=torch.ones((64,16),device='cuda')
   if values:qa[:,:32]=2;qb[:32]=3;qb[32:]=2
   a=qa.to(torch.float8_e4m3fn);b=qb.to(torch.float8_e4m3fn)
   sa=torch.tensor(ea,device='cuda',dtype=torch.uint8).repeat(16,1);sb=torch.tensor(eb,device='cuda',dtype=torch.uint8).repeat(16,1)
   out=torch.full((272,),-777,device='cuda',dtype=torch.float32);k[(1,1,1)](a,b,sa,sb,out);torch.cuda.synchronize()
   af=qa.double()*torch.tensor([2.0**(e-127) for e in ea],device='cuda').repeat_interleave(32)[None,:]
   bf=qb.double()*torch.tensor([2.0**(e-127) for e in eb],device='cuda').repeat_interleave(32)[:,None]
   ref=af@bf;torch.testing.assert_close(out[:256].reshape(16,16).double(),ref,atol=0,rtol=0);assert bool((out[256:]==-777).all())
   row['tests'].append({'scale_a_bits':ea,'scale_b_bits':eb,'vary_quantized_values':values,'actual00':out[0].item(),'reference00':ref[0,0].item(),'guard_ok':True})
 report['cases']['scaled']=row
 if args.check:report['device']=torch.cuda.get_device_name()
 (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
