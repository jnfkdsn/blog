"""One shape family, two workspace budgets. Last row count is held out."""
import ctypes as ct
import time
from common import ROOT, torch, save, med, single, events
import triton
import triton.language as tl

lib=ct.CDLL(str(ROOT/'library.so'))
ptr,i=ct.c_void_p,ct.c_int
lib.new_plan.restype=ptr
lib.free_plan.argtypes=[ptr]
lib.init_lt.argtypes=[ptr,i,i,i,ct.c_size_t]
lib.info_lt.argtypes=[ptr,i,ptr]
lib.call_lt.argtypes=[ptr,i,ptr,ptr,ptr,ptr,ptr,i]

@triton.jit
def groups(X,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
           BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,G:tl.constexpr):
    task=tl.program_id(0)
    rows=tl.cdiv(M,BM)
    cols=tl.cdiv(N,BN)
    first=task//(G*cols)*G
    height=tl.minimum(G,rows-first)
    local=task%(G*cols)
    r=(first+local%height)*BM+tl.arange(0,BM)
    c=local//height*BN+tl.arange(0,BN)
    u=tl.arange(0,BK)
    z=tl.full((BM,BN),0.,tl.float32)
    for s in range(K//BK):
        a=tl.load(X+r[:,None]*K+s*BK+u[None,:],r[:,None]<M,0.)
        b=tl.load(W+c[None,:]*K+s*BK+u[:,None])
        z=tl.dot(a,b,z)
    tl.store(Y+r[:,None]*N+c[None,:],z,r[:,None]<M)

def compare(m,w):
    n,k=w.shape
    assert n==4096 and k==2048
    x=(torch.randn((m,k),device='cuda')*0.125).half()
    y=torch.empty((m,n),device='cuda')
    space=torch.empty(4<<20,device='cuda',dtype=torch.uint8)
    assert all(t.data_ptr()%256==0 for t in [w,x,y,space])
    stream=torch.cuda.current_stream().cuda_stream
    plans, funcs, meta, first, verify=[],{},{},{},{}
    def lt(p,idx,budget,repeat):
        status=lib.call_lt(p,idx,x.data_ptr(),w.data_ptr(),y.data_ptr(),
                           space.data_ptr() if budget else None,stream,repeat)
        if status: raise RuntimeError(status)
    ref=None
    def run(key,fn,start):
        nonlocal ref
        fn(1)
        torch.cuda.synchronize()
        first[key]=round((time.perf_counter()-start)*1e6,2)
        if ref is None:
            ref=(x.double()@w.double().T).float()
        err=(ref-y).abs().max().item()
        assert err<0.001,(key,err)
        verify[key]=err
        funcs[key]=fn
        y.fill_(torch.nan)
        torch.cuda.synchronize()
    try:
        for limit in (0,4):
            budget=limit<<20
            torch.cuda.synchronize()
            t=time.perf_counter()
            plan=lib.new_plan()
            plans.append(plan)
            count=lib.init_lt(plan,m,n,k,budget)
            assert count>0,count
            for j in range(count):
                row=(i*8)()
                assert lib.info_lt(plan,j,row)==0
                key=f'lt{limit}.{j}'
                meta[key]=list(row)
                if j: t=time.perf_counter()
                run(key,lambda r,p=plan,o=j,b=budget:lt(p,o,b,r),t)
        for g in (1,8):
            grid=(triton.cdiv(m,32)*triton.cdiv(n,64),)
            fn=groups[grid]
            run(f'g{g}',single(lambda g=g:fn(x,w,y,m,n,k,32,64,32,g,num_warps=4,num_stages=3)),
                time.perf_counter())
        samples=events(funcs,repeat=40)
        print(m,med(samples),flush=True)
        return dict(m=m,config=meta,first_sync_us=first,max_abs=verify,samples_us=samples)
    finally:
        torch.cuda.synchronize()
        for plan in plans:
            lib.free_plan(plan)

if __name__=='__main__':
    torch.manual_seed(2026)
    w=(torch.randn((4096,2048),device='cuda')*0.125).half()
    runs=[compare(m,w) for m in (1,8,128,512,37)]
    save('choices',triton=triton.__version__,lt_version=lib.version_lt(),
         config_fields=['id','tile','split','stages','reduction','swizzle','custom','bytes'],
         n=4096,k=2048,held_out=37,runs=runs)
