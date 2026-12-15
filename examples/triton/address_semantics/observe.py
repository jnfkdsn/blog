"""Observe pointer/mask contracts, strided views, and two stencil boundaries."""
import argparse,hashlib,json,os
from pathlib import Path
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE=Path(__file__).resolve().parent

@triton.jit
def tile_tail(x,out,M,N,s0,s1,row0,col0):
    i=row0+tl.arange(0,2)[:,None]
    j=col0+tl.arange(0,4)[None,:]
    p=x+i*s0+j*s1
    ok=(i<M)&(j<N)
    v=tl.load(p,mask=ok,other=0.)
    oi=tl.arange(0,2)[:,None]*4+tl.arange(0,4)[None,:]
    tl.store(out+oi,v)

@triton.jit
def select_after_load(x,out,N):
    j=tl.arange(0,8)
    v=tl.where(j<N,tl.load(x+j),0.)
    tl.store(out+j,v)

@triton.jit
def masked_load(x,out,N):
    j=tl.arange(0,8)
    v=tl.load(x+j,mask=j<N,other=0.)
    tl.store(out+j,v)

@triton.jit
def difference(x,out,N,FULL:tl.constexpr):
    j=tl.arange(0,8)
    if FULL:
        a=tl.load(x+j,mask=j<N,other=0.)
        b=tl.load(x+j+2,mask=j+2<N,other=0.)
        tl.store(out+j,b-a,mask=j<N)
    else:
        a=tl.load(x+j,mask=j<N-2,other=0.)
        b=tl.load(x+j+2,mask=j<N-2,other=0.)
        tl.store(out+j,b-a,mask=j<N-2)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE.parent/'runs/address_semantics');p.add_argument('--check',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if triton.__version__!='3.8.0':raise RuntimeError('Use Triton3.8.0')
    os.environ['TRITON_CACHE_DIR']=str((args.output/'.cache').resolve())
    sig={'x':'*fp32','out':'*fp32','N':'i32'}
    cases=[('tile_tail',tile_tail,{'x':'*fp32','out':'*fp32',**{k:'i32' for k in ['M','N','s0','s1','row0','col0']}},{}),
           ('where',select_after_load,sig,{}),('masked',masked_load,sig,{}),
           ('valid_difference',difference,{**sig,'FULL':'constexpr'},{'FULL':False}),
           ('zero_difference',difference,{**sig,'FULL':'constexpr'},{'FULL':True})]
    compiled={};records=[]
    for name,fn,signature,const in cases:
        k=triton.compile(ASTSource(fn,signature,constexprs=const),target=GPUTarget('cuda',89,32),options={'num_warps':4});compiled[name]=k
        folder=args.output/name;folder.mkdir(exist_ok=True)
        for stage in ['ttir','ttgir','llir','ptx']:
            text=k.asm[stage]
            if stage in ['ttir','ttgir']:
                from triton._C.libtriton import ir,nvidia
                ctx=ir.context();ir.load_dialects(ctx);nvidia.load_dialects(ctx);tmp=folder/'raw.mlir';tmp.write_text(text)
                text=ir.parse_mlir_module(str(tmp.resolve()),ctx).str_nodebug();tmp.unlink()
            (folder/f'kernel.{stage}.txt').write_text(text+'\n')
        records.append({'case':name,'signature':signature,'constexprs':const})
    checks=[]
    if args.check:
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,9):raise RuntimeError('sm_89 required')
        base=torch.arange(24,device='cuda',dtype=torch.float32).reshape(3,8)
        for view,origin in [(base[:,:5],(2,4)),(base[:,:5].T,(4,2))]:
            out=torch.full((16,),91.,device='cuda');m,n=view.shape;s0,s1=view.stride();r,c=origin
            compiled['tile_tail'][(1,1,1)](view,out,m,n,s0,s1,r,c)
            want=torch.zeros((2,4),device='cuda')
            for i in range(2):
                for j in range(4):
                    if r+i<m and c+j<n:want[i,j]=view[r+i,c+j]
            torch.testing.assert_close(out[:8],want.flatten());assert (out[8:]==91).all()
            checks.append({'case':'tile_tail','shape':[m,n],'strides':[s0,s1],'origin':[r,c],'output':out[:8].tolist()})
        for n in [1,2,5,8]:
            x=torch.arange(n,device='cuda',dtype=torch.float32)+1
            for full in [False,True]:
                name='zero_difference' if full else 'valid_difference';out=torch.full((16,),91.,device='cuda')
                compiled[name][(1,1,1)](x,out,n)
                count=n if full else max(n-2,0);expected=torch.full_like(out,91.)
                for j in range(count):expected[j]=(x[j+2] if j+2<n else 0)-x[j]
                torch.testing.assert_close(out,expected)
                checks.append({'case':name,'n':n,'output':out[:8].tolist(),'guard_unchanged':True})
        x=torch.tensor([float('nan'),-2.,-3.],device='cuda');out=torch.full((16,),91.,device='cuda')
        compiled['masked'][(1,1,1)](x,out,3)
        expected=torch.zeros(8,device='cuda');expected[:3]=x
        torch.testing.assert_close(out[:8],expected,equal_nan=True);assert(out[8:]==91).all()
        checks.append({'case':'masked_nan','valid_nan_preserved':True,'masked_positions_zero':True})
        # where case is intentionally compile-only: it requires eight readable
        # inputs even when N<8. Never launch it on a three-element allocation.
    report={'triton':triton.__version__,'commit':'c01b6774b1865984607d89d89d3a10833de92037','target':'sm_89','cases':records,'device_checks':checks,'unsafe_where_launched':False,'observer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('compiled',len(records),'device cases',len(checks))
if __name__=='__main__':main()
