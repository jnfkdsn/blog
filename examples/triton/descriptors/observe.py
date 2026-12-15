"""One descriptor block access: ordinary pointers on sm89 and TMA on sm90/sm100."""
import argparse,json,importlib.util,os,re
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton._C.libtriton import ir
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('helpers',HERE.parent/'software_pipeline/observe.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)

@triton.jit
def read_tile(x,y,M:tl.constexpr,N:tl.constexpr,SX:tl.constexpr,
              ROW:tl.constexpr,COL:tl.constexpr,BN:tl.constexpr,PAD:tl.constexpr,LAST:tl.constexpr):
    desc=tl.make_tensor_descriptor(x,[M,N],[SX,LAST],[32,BN],padding_option=PAD)
    values=desc.load([ROW,COL])
    pos=tl.arange(0,32)[:,None]*BN+tl.arange(0,BN)[None,:]
    tl.store(y+pos,values)

@triton.jit
def write_tile(x,y,M:tl.constexpr,N:tl.constexpr,SX:tl.constexpr,
               ROW:tl.constexpr,COL:tl.constexpr,BN:tl.constexpr):
    pos=tl.arange(0,32)[:,None]*BN+tl.arange(0,BN)[None,:]
    values=tl.load(x+pos)
    desc=tl.make_tensor_descriptor(y,[M,N],[SX,1],[32,BN])
    desc.store([ROW,COL],values)


def source_for(fn,shape,offset,bn=32,pad='zero',last=1):
    vals=dict(zip(['M','N','SX'],shape));vals.update(ROW=offset[0],COL=offset[1],BN=bn)
    if fn is read_tile:vals.update(PAD=pad,LAST=last)
    return ASTSource(fn,{'x':'*fp16','y':'*fp16',**{k:'constexpr' for k in vals}},constexprs=vals,attrs={(i,):[('tt.divisibility',16)] for i in range(2)})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--triton-opt',required=True,type=Path);ap.add_argument('--out',type=Path,default=HERE.parent/'results/descriptors');ap.add_argument('--bn',type=int,default=32);ap.add_argument('--check',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/descriptors'))
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','block':[32,args.bn],'targets':{},'gpu':[],'rejections':[]}
    for cap in [89,90,100]:
        target=GPUTarget('cuda',cap,32);backend=CUDABackend(target);options=backend.parse_options({'num_warps':4,'num_stages':1})
        for name,fn in [('load',read_tile),('store',write_tile)]:
            dest=args.out/f'sm{cap}_{name}';dest.mkdir(exist_ok=True);source=source_for(fn,(35,65,80),(32,64),args.bn)
            ctx=ir.context();ir.load_dialects(ctx);backend.load_dialects(ctx)
            mod=source.make_ir(target,options,backend.get_codegen_implementation(options),backend.get_module_map(),ctx)
            (dest/'frontend.mlir').write_text(mod.str_nodebug())
            kernel=triton.compile(source,target=target,options={'num_warps':4,'num_stages':1})
            for ext in ['ttir','ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(kernel.asm[ext])
            h.clean(dest/'kernel.ttir',dest/'ttir.mlir');h.clean(dest/'kernel.ttgir',dest/'ttgir.mlir')
            if cap==89:
                h.native(args.triton_opt,dest/'frontend.mlir',dest/'expanded.mlir',['--triton-rewrite-tensor-descriptor-to-pointer','--canonicalize','--cse'])
            else:
                h.native(args.triton_opt,dest/'ttir.mlir',dest/'initial.mlir',[f'--convert-triton-to-tritongpu=target=cuda:{cap} num-warps=4','--tritongpu-coalesce','--tritongpu-remove-layout-conversions'])
                h.native(args.triton_opt,dest/'initial.mlir',dest/'encoded.mlir',['--triton-nvidia-optimize-descriptor-encoding'])
                h.native(args.triton_opt,dest/'encoded.mlir',dest/'tma.mlir',['--triton-nvidia-tma-lowering'])
            ptx=kernel.asm['ptx'];report['targets'][f'sm{cap}_{name}']={'shared':kernel.metadata.shared,'global_scratch_size':kernel.metadata.global_scratch_size,'global_scratch_align':kernel.metadata.global_scratch_align,'tensor_copy_instructions':[x.strip() for x in ptx.splitlines() if 'cp.async.bulk.tensor' in x],'wait_instructions':[x.strip() for x in ptx.splitlines() if 'mbarrier.try_wait' in x or 'cp.async.bulk.wait_group' in x],'target_directive':next(x for x in ptx.splitlines() if x.startswith('.target'))}
    for bn,last in [(4,1),(32,2)]:
        try:triton.compile(source_for(read_tile,(35,65,80),(0,0),bn,last=last),target=GPUTarget('cuda',89,32))
        except Exception as e:
            chain=[];cur=e
            while cur is not None:chain.append(str(cur));cur=cur.__cause__
            report['rejections'].append({'BN':bn,'last_stride':last,'diagnostic':chain[-1]})
        else:raise AssertionError('invalid descriptor accepted')
    if args.check:
        import torch
        report['device']=torch.cuda.get_device_name()
        for shape,offset in [((35,65,80),(0,0)),((35,65,80),(32,64)),((1,8,16),(0,0)),((35,65,80),(64,96))]:
            m,n,s=shape;row,col=offset
            raw=torch.arange(m*s,device='cuda').remainder(251).half().reshape(m,s)
            for pad in ['zero','nan']:
                out=torch.full((32*args.bn+8,),-777.,device='cuda',dtype=torch.float16)
                ker=triton.compile(source_for(read_tile,shape,offset,args.bn,pad),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':1})
                ker[(1,1,1)](raw,out);torch.cuda.synchronize()
                reference=torch.full((32,args.bn),float('nan') if pad=='nan' else 0.,device='cuda',dtype=torch.float16)
                rr=max(0,min(32,m-row));cc=max(0,min(args.bn,n-col))
                if rr and cc:reference[:rr,:cc]=raw[row:row+rr,col:col+cc]
                torch.testing.assert_close(out[:32*args.bn].reshape(32,args.bn),reference,atol=0,rtol=0,equal_nan=True);assert bool((out[32*args.bn:]==-777).all())
                report['gpu'].append({'shape':shape,'offset':offset,'operation':'load','padding':pad,'valid_elements':rr*cc,'exact':True,'guard_ok':True})
            inp=torch.arange(32*args.bn,device='cuda').remainder(251).half();out=torch.full((m*s+8,),-777.,device='cuda',dtype=torch.float16)
            ker=triton.compile(source_for(write_tile,shape,offset,args.bn),target=GPUTarget('cuda',89,32),options={'num_warps':4,'num_stages':1});ker[(1,1,1)](inp,out);torch.cuda.synchronize()
            reference=torch.full_like(out,-777);rr=max(0,min(32,m-row));cc=max(0,min(args.bn,n-col))
            if rr and cc:reference[:m*s].reshape(m,s)[row:row+rr,col:col+cc]=inp.reshape(32,args.bn)[:rr,:cc]
            torch.testing.assert_close(out,reference,atol=0,rtol=0);report['gpu'].append({'shape':shape,'offset':offset,'operation':'store','valid_elements':rr*cc,'exact':True,'guard_ok':True})
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
