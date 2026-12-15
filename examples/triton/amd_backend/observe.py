"""Compile identical block programs for CDNA3/CDNA4, without a GPU driver."""
import argparse,importlib.util,json,os,re
from pathlib import Path
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton._C.libtriton import ir,amd
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('helpers',HERE.parent/'software_pipeline/observe.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)

def clean(source,dest):
    ctx=ir.context();ir.load_dialects(ctx);amd.load_dialects(ctx)
    mod=ir.parse_mlir_module(str(source.resolve()),ctx);mod.context=ctx;dest.write_text(mod.str_nodebug())

@triton.jit
def add(x,y,z):
    i=tl.arange(0,256)
    tl.store(z+i,tl.load(x+i)+tl.load(y+i))

@triton.jit
def row_sum(x,y):
    i=tl.arange(0,256)
    tl.store(y,tl.sum(tl.load(x+i),0))

@triton.jit
def matmul(a,b,c):
    i=tl.arange(0,64);j=tl.arange(0,64);k=tl.arange(0,32)
    av=tl.load(a+i[:,None]*32+k[None,:])
    bv=tl.load(b+k[:,None]*64+j[None,:])
    value=tl.dot(av,bv)
    tl.store(c+i[:,None]*64+j[None,:],value)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE.parent/'results/amd_backend');p.add_argument('--nonk',type=int,default=0);p.add_argument('--triton-opt',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/amd_backend'))
    report={'version':triton.__version__,'source_commit':'c01b6774b1865984607d89d89d3a10833de92037','matrix_instr_nonkdim':a.nonk,'device_validation':False,'cases':{}}
    for arch in ['gfx942','gfx950']:
        for name,fn,sig in [('add',add,{'x':'*fp32','y':'*fp32','z':'*fp32'}),('sum',row_sum,{'x':'*fp32','y':'*fp32'}),('matmul',matmul,{'a':'*fp16','b':'*fp16','c':'*fp32'})]:
            key=arch+'_'+name;d=a.out/key;d.mkdir(exist_ok=True)
            ker=triton.compile(ASTSource(fn,sig,attrs={(i,):[('tt.divisibility',16)] for i in range(len(sig))}),target=GPUTarget('hip',arch,64),options={'num_warps':4,'num_stages':1,'matrix_instr_nonkdim':a.nonk})
            for ext in ['ttir','ttgir','llir','amdgcn']:(d/f'kernel.{ext}{".txt" if ext=="amdgcn" else ""}').write_text(ker.asm[ext])
            clean(d/'kernel.ttir',d/'ttir.mlir');clean(d/'kernel.ttgir',d/'ttgir.mlir')
            prefix=[f'--convert-triton-to-tritongpu=target=hip:{arch} num-warps=4 threads-per-warp=64','--tritongpu-coalesce','--tritongpu-remove-layout-conversions','--tritongpu-optimize-thread-locality']
            h.native(a.triton_opt,d/'ttir.mlir',d/'before.mlir',prefix)
            if name=='matmul':
                h.native(a.triton_opt,d/'before.mlir',d/'mfma.mlir',[f'--tritonamdgpu-accelerate-matmul=gfx-arch={arch} matrix-instruction-size={a.nonk} kPack=1'])
            h.native(a.triton_opt,d/'ttgir.mlir',d/'allocated.mlir',[f'--allocate-amdgpu-shared-memory=arch={arch}'])
            (d/'metadata.json').write_text(json.dumps(ker.metadata._asdict(),indent=2,default=str)+'\n')
            asm=ker.asm['amdgcn'];r={'shared':ker.metadata.shared,'warps':ker.metadata.num_warps,'warp_size':ker.metadata.warp_size,'hsaco_bytes':len(ker.asm['hsaco']),'mfma_instructions':dict((op,len(re.findall(r'\b'+re.escape(op)+r'\b',asm))) for op in sorted(set(re.findall(r'\bv_mfma_\w+',asm)))),'wavefront_size':re.findall(r'\.wavefront_size:\s+(\d+)',asm)}
            report['cases'][key]=r;print(key,r,flush=True)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
