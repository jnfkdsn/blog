"""Capture real LLVM translation/optimization and the NVIDIA toolchain."""
import argparse,json,os,re,subprocess
from pathlib import Path
os.environ.setdefault('TRITON_ALWAYS_COMPILE','1')
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton._C.libtriton import llvm
HERE=Path(__file__).resolve().parent

@triton.jit
def affine(x,y,scale,bias,n,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=tl.load(x+i,i<n,other=0)
    result=value*scale+bias
    tl.store(y+i,result,i<n)


def capture(dest,block,fusion):
    dest.mkdir(parents=True,exist_ok=True)
    original_translate=llvm.to_module;original_optimize=llvm.optimize_module
    def translate(module,context):
        (dest/'llvm_dialect.mlir').write_text(module.str_nodebug())
        return original_translate(module,context)
    def optimize(module,*args,**kwargs):
        (dest/'before_o3.llir').write_text(str(module))
        result=original_optimize(module,*args,**kwargs)
        (dest/'after_o3.llir').write_text(str(module))
        return result
    llvm.to_module=translate;llvm.optimize_module=optimize
    try:
        k=triton.compile(ASTSource(affine,
            {'x':'*fp32','y':'*fp32','scale':'fp32','bias':'fp32','n':'i32','BLOCK':'constexpr'},
            constexprs={'BLOCK':block},attrs={(i,):[('tt.divisibility',16)] for i in [0,1]}),
            target=GPUTarget('cuda',89,32),options={'num_warps':4,'enable_fp_fusion':fusion})
    finally:
        llvm.to_module=original_translate;llvm.optimize_module=original_optimize
    for ext in ['ttir','ttgir','llir','ptx']:(dest/f'kernel.{ext}').write_text(k.asm[ext])
    return k


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/target_toolchain');ap.add_argument('--check',action='store_true');ap.add_argument('--block',type=int,default=256);args=ap.parse_args()
    assert triton.__version__=='3.8.0';assert args.block>0 and args.block&(args.block-1)==0
    os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/target_toolchain'))
    bin_dir=Path(triton.__file__).parent/'backends/nvidia/bin'
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','block':args.block,'gpu':args.check,'ptxas_version':subprocess.check_output([str(bin_dir/'ptxas'),'--version'],text=True),'cases':{}}
    if args.check:
        import torch
        report['device']=torch.cuda.get_device_name()
    for fusion in [True,False]:
        name='fusion_on' if fusion else 'fusion_off';dest=args.out/name
        k=capture(dest,args.block,fusion)
        row={'enable_fp_fusion':fusion,'loaded_after_compile':k.module is not None,'tests':[]}
        scratch=HERE/'runs'/str(args.block)/name;scratch.mkdir(parents=True,exist_ok=True)
        cubin=scratch/'kernel.cubin';cubin.write_bytes(k.asm['cubin'])
        for flag,filename in [('--dump-sass','kernel.sass.txt'),('--dump-resource-usage','resources.txt')]:
            (dest/filename).write_text(subprocess.check_output([str(bin_dir/'cuobjdump'),flag,str(cubin)],text=True))
        # Reassemble published PTX using the flags selected by make_cubin.
        cmd=[str(bin_dir/'ptxas'),'-lineinfo',*([] if fusion else ['--fmad=false']),'-v','--regAllocOptLevel=2','--gpu-name=sm_89',str(dest/'kernel.ptx'),'-o',str(scratch/'reassembled.cubin')]
        p=subprocess.run(cmd,text=True,capture_output=True,check=True);(dest/'ptxas.txt').write_text(p.stderr)
        row['ptxas_flags']=cmd[1:-4]+['--gpu-name=sm_89','kernel.ptx','-o','runs/reassembled.cubin']
        if args.check:
            for n in [0,1,127,128,129,1000]:
                x=torch.arange(max(n,1),device='cuda',dtype=torch.float32)-100
                out=torch.full((max(n,1)+16,),-777.,device='cuda')
                k[(triton.cdiv(n,args.block),1,1)](x,out,2.,3.,n)
                torch.cuda.synchronize();assert torch.equal(out[:n],2*x[:n]+3) and bool((out[n:]==-777).all())
                row['tests'].append({'n':n,'exact':True,'guard_ok':True})
            x=torch.tensor([1.+2.**-23],device='cuda');out=torch.empty_like(x)
            k[(1,1,1)](x,out,1.-2.**-23,-1.,1);torch.cuda.synchronize()
            row['cancellation_result']=out.item();assert out.item()==(-2.**-46 if fusion else 0.)
            row.update({'registers':k.n_regs,'spill_words':k.n_spills,'shared':k.metadata.shared,'loaded_after_launch':k.module is not None})
        report['cases'][name]=row;print(name,row,flush=True)
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
