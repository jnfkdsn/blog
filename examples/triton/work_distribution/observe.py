"""Task ordering, persistent traversal and split-K using one tiled GEMM body."""
import argparse,json,statistics,os,importlib.util
from pathlib import Path
import triton
import triton.language as tl
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('resources',HERE.parent/'register_pressure/observe.py');resources=importlib.util.module_from_spec(spec);spec.loader.exec_module(resources)

@triton.jit
def tile_coords(task, GM:tl.constexpr, GN:tl.constexpr, GROUP:tl.constexpr):
    group=task//(GROUP*GN)
    first=group*GROUP
    height=tl.minimum(GM-first,GROUP)
    inside=task%(GROUP*GN)
    return first+inside%height,inside//height

@triton.jit
def mapping(out, GM:tl.constexpr,GN:tl.constexpr,GROUP:tl.constexpr):
    pid=tl.program_id(0)
    for task in range(pid,GM*GN,tl.num_programs(0)):
        mi,ni=tile_coords(task,GM,GN,GROUP)
        tl.store(out+task*3,mi)
        tl.store(out+task*3+1,ni)
        tl.store(out+task*3+2,pid)

@triton.jit
def matmul(a,b,c,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
           BM:tl.constexpr,BN:tl.constexpr,GROUP:tl.constexpr,SPLIT:tl.constexpr):
    gm,gn=tl.cdiv(M,BM),tl.cdiv(N,BN)
    part=tl.program_id(1)
    chunk:tl.constexpr=tl.cdiv(K,32*SPLIT)*32
    for task in range(tl.program_id(0),gm*gn,tl.num_programs(0)):
        mi,ni=tile_coords(task,gm,gn,GROUP)
        m=mi*BM+tl.arange(0,BM)
        n=ni*BN+tl.arange(0,BN)
        acc=tl.full((BM,BN),0,tl.float32)
        for start in range(part*chunk,(part+1)*chunk,32):
            k=start+tl.arange(0,32)
            av=tl.load(a+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),other=0)
            bv=tl.load(b+k[:,None]*N+n[None,:],(k[:,None]<K)&(n[None,:]<N),other=0)
            acc=tl.dot(av,bv,acc)
        tl.store(c+part*M*N+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

@triton.jit
def merge(partials,out,TOTAL:tl.constexpr,SPLIT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=tl.full((BLOCK,),0,tl.float32)
    for p in range(SPLIT):
        value+=tl.load(partials+p*TOTAL+i,i<TOTAL,other=0)
    tl.store(out+i,value,i<TOTAL)


def coords(gm,gn,group):
    return [(i,j) for first in range(0,gm,group) for j in range(gn) for i in range(first,min(first+group,gm))]

def snapshot(kernel,path):
    path.mkdir(parents=True,exist_ok=True)
    for ext in ['ttir','ttgir','ptx']:(path/f'kernel.{ext}').write_text(kernel.asm[ext])
    from triton._C.libtriton import ir
    from triton._C.libtriton import nvidia
    ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx)
    for ext in ['ttir','ttgir']:
        mod=ir.parse_mlir_module(str(path/f'kernel.{ext}'),ctx)
        (path/f'{ext}.mlir').write_text(mod.str_nodebug())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE.parent/'results/work_distribution');ap.add_argument('--bench',action='store_true');ap.add_argument('--group',type=int,default=4);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    assert triton.__version__=='3.8.0';os.environ.setdefault('TRITON_CACHE_DIR',str(HERE.parent/'.cache/work_distribution'))
    import torch
    from triton.testing import do_bench_cudagraph
    sm=torch.cuda.get_device_properties('cuda').multi_processor_count
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','device':torch.cuda.get_device_name(),'sms':sm,'group':args.group,'mapping':[],'checks':[],'bench':{}}
    for gm,gn in [(5,3),(1,1),(9,4)]:
        for group in [1,args.group]:
            for p in [1,3,gm*gn]:
                out=torch.full((gm*gn,3),-1,dtype=torch.int32,device='cuda')
                ker=mapping[(p,)](out,gm,gn,group)
                got=out.cpu().tolist();expected=[[i,j,k%p] for k,(i,j) in enumerate(coords(gm,gn,group))];assert got==expected
                report['mapping'].append({'gm':gm,'gn':gn,'group':group,'programs':p,'tasks':got})
    def prepare(shape,group,persistent,split,inputs=None):
        m,n,k=shape;bm,bn=32,64;q=triton.cdiv(m,bm)*triton.cdiv(n,bn);p=min(q,persistent) if persistent else q
        a,b=inputs if inputs is not None else (torch.randint(-2,3,(m,k),device='cuda').half(),torch.randint(-2,3,(k,n),device='cuda').half())
        parts=torch.full((split*m*n+16,),-777.,device='cuda');out=parts if split==1 else torch.full((m*n+16,),-777.,device='cuda')
        def launch():
            ker=matmul[(p,split)](a,b,parts,m,n,k,bm,bn,group,split,num_warps=4,num_stages=3)
            if split>1:merge[(triton.cdiv(m*n,256),)](parts,out,m*n,split,256)
            return ker
        ker=launch();torch.cuda.synchronize();ref=a.double()@b.double();torch.testing.assert_close(out[:m*n].reshape(m,n).double(),ref,atol=0,rtol=0)
        assert bool((parts[split*m*n:]==-777).all()) and bool((out[m*n:]==-777).all())
        return launch,ker,{'shape':shape,'group':group,'programs_x':p,'split':split,'ctas':p*split,'output_tasks':q,'partial_bytes':split*m*n*4 if split>1 else 0,'exact':True,'guard_ok':True}
    torch.manual_seed(71)
    for shape in [(17,19,0),(33,65,33),(129,257,65),(64,64,512)]:
        for group,p,split in [(1,0,1),(args.group,0,1),(args.group,3,1),(args.group,3,4),(args.group,0,16)]:
            launch,ker,row=prepare(shape,group,p,split);report['checks'].append(row)
            if shape==(129,257,65):snapshot(ker,args.out/f'main_g{group}_p{p}_s{split}')
    if args.bench:
        for label,shape,choices in [('many_tiles',(1024,1024,512),[(1,0,1),(args.group,0,1),(args.group,sm,1),(args.group,2*sm,1)]),('few_tiles',(64,64,4096),[(1,0,1),(1,0,4),(1,0,16)])]:
            launches={};rows={};times={}
            m,n,k=shape;inputs=(torch.randint(-2,3,(m,k),device='cuda').half(),torch.randint(-2,3,(k,n),device='cuda').half())
            for group,p,split in choices:
                key=f'g{group}_p{p}_s{split}';launch,ker,row=prepare(shape,group,p,split,inputs);launches[key]=launch;rows[key]=row;times[key]=[]
                row.update(resources.resources(ker));snapshot(ker,args.out/label/key)
                for _ in range(10):launch()
            torch.cuda.synchronize();keys=list(launches)
            for round in range(6):
                for key in keys if round%2==0 else keys[::-1]:times[key].append(1000*do_bench_cudagraph(launches[key],rep=30))
            for key,row in rows.items():row.update(samples_us=times[key],median_us=statistics.median(times[key]))
            report['bench'][label]=rows
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['sms','checks','bench']},indent=2))
if __name__=='__main__':main()
