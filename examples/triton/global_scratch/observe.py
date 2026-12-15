"""Native global-scratch allocation -> hidden pointer -> per-CTA device writes."""
import argparse,json,os,subprocess,importlib.util,math
from pathlib import Path
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('helpers',HERE.parent/'software_pipeline/observe.py');helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)

@triton.jit
def partial_sum(x,p,ROWS:tl.constexpr,COLS:tl.constexpr,PARTS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);part=tl.program_id(1)
    j=part*BLOCK+tl.arange(0,BLOCK)
    v=tl.load(x+row*COLS+j,j<COLS,other=0)
    total=tl.sum(v,0)
    tl.store(p+row*PARTS+part,total)

@triton.jit
def finish_sum(p,out,PARTS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);i=tl.arange(0,BLOCK)
    v=tl.load(p+row*PARTS+i,i<PARTS,other=0)
    tl.store(out+row,tl.sum(v,0))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--triton-opt',type=Path,required=True);ap.add_argument('--out',type=Path,default=HERE.parent/'results/global_scratch');ap.add_argument('--alignment',type=int,choices=[64,256],default=64);ap.add_argument('--check',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/global_scratch'))
    source=args.out/'input.ttgir';source.write_text((HERE/'input.ttgir').read_text().replace('alignment = 64',f'alignment = {args.alignment}'))
    helpers.native(args.triton_opt,source,args.out/'allocated.mlir',['--tritongpu-global-scratch-memory-allocation'])
    helpers.native(args.triton_opt,HERE/'calls.mlir',args.out/'calls_allocated.mlir',['--tritongpu-global-scratch-memory-allocation'])
    helpers.native(args.triton_opt,args.out/'allocated.mlir',args.out/'lowered.mlir',['--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88','--reconcile-unrealized-casts'])
    kernel=triton.compile(str(source.resolve()),target=GPUTarget('cuda',89,32))
    for ext in ['llir','ptx']:(args.out/f'kernel.{ext}').write_text(kernel.asm[ext])
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','alignment':args.alignment,'scratch_per_cta':kernel.metadata.global_scratch_size,'metadata_alignment':kernel.metadata.global_scratch_align,'checks':[],'partial_sums':[]}
    if args.check:
        import torch
        from triton.runtime import _allocation
        report['device']=torch.cuda.get_device_name();retained=[];events=[]
        def allocator(size,alignment,stream):
            backing=torch.full((size+alignment,),165,dtype=torch.uint8,device='cuda')
            shift=(-backing.data_ptr())%alignment;buf=backing[shift:shift+size]
            assert buf.data_ptr()%alignment==0
            retained.append((backing,buf));events.append({'size':size,'alignment':alignment,'stream_matches':stream==torch.cuda.current_stream().cuda_stream})
            return buf
        old=_allocation._allocator.get()
        try:
            triton.set_allocator(_allocation.NullAllocator())
            dummy=torch.empty((1,),device='cuda',dtype=torch.int32)
            try:kernel[(1,1,1)](dummy)
            except RuntimeError as e:report['missing_allocator']=str(e)
            else:raise AssertionError('expected missing allocator error')
            triton.set_allocator(allocator)
            size=kernel.metadata.global_scratch_size;offset_b=math.ceil(100/args.alignment)*args.alignment
            for grid in [(1,1,1),(3,1,1),(2,3,2)]:
                q=math.prod(grid);out=torch.full((q+8,),-777,dtype=torch.int32,device='cuda')
                kernel[grid](out);torch.cuda.synchronize()
                torch.testing.assert_close(out[:q],2*torch.arange(q,device='cuda',dtype=torch.int32)+110,rtol=0,atol=0)
                assert bool((out[q:]==-777).all());raw=retained[-1][1].cpu();expected=torch.full((q*size,),165,dtype=torch.uint8)
                for i in range(q):
                    expected[i*size:i*size+4]=torch.tensor([i+10],dtype=torch.int32).view(torch.uint8)
                    expected[i*size+offset_b:i*size+offset_b+4]=torch.tensor([i+100],dtype=torch.int32).view(torch.uint8)
                assert torch.equal(raw,expected)
                report['checks'].append({'grid':grid,'ctas':q,'allocated_bytes':events[-1]['size'],'A_offset':0,'B_offset':offset_b,'exact':True,'untouched_bytes_ok':True})
        finally:triton.set_allocator(old)
        report['allocator_events']=events
        for rows,cols in [(128,4096),(3,2051),(1,1),(2,0)]:
            parts=max(1,triton.cdiv(cols,1024));x=torch.randint(-2,3,(rows,cols),device='cuda').float();p=torch.full((rows*parts+8,),-777.,device='cuda');out=torch.full((rows+8,),-777.,device='cuda')
            first=partial_sum[(rows,parts)](x,p,rows,cols,parts,1024)
            second=finish_sum[(rows,)](p,out,parts,triton.next_power_of_2(parts))
            torch.cuda.synchronize();torch.testing.assert_close(out[:rows].double(),x.double().sum(1),atol=0,rtol=0)
            assert bool((p[rows*parts:]==-777).all()) and bool((out[rows:]==-777).all())
            assert first.metadata.global_scratch_size==second.metadata.global_scratch_size==0
            report['partial_sums'].append({'shape':[rows,cols],'parts':parts,'explicit_partial_bytes':rows*parts*4,'hidden_scratch_bytes':0,'exact':True,'guard_ok':True})
            if rows==128:
                for label,ker in [('partial',first),('finish',second)]:
                    (args.out/f'{label}.ttir').write_text(ker.asm['ttir']);(args.out/f'{label}.ptx').write_text(ker.asm['ptx'])
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
