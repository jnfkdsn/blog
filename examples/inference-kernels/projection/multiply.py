import ctypes as ct
import sys
from common import torch, ROOT, save, med, events

kinds = ['dot', 'block', 'plain', 'pad', 'one', 'two', 'split', 'stream']
lib = ct.CDLL(str(ROOT / 'tiles.so'))
lib.run.argtypes = [ct.c_int] + [ct.c_void_p]*4 + [ct.c_int]*6 + [ct.c_void_p]

class Product:
    def __init__(self, name, x, w, parts=1, *, out=None, scratch=None):
        m,k = x.shape
        n,d = w.shape
        tiles = ((n+31)//32) * ((m+31)//32)
        steps = (k+15)//16
        kind = kinds.index(name)
        assert min(m,n,k)>0 and k==d and m<1048576
        assert kind<4 or k%8==0
        assert 1<=parts<=(steps if name=='split' else tiles*steps if name=='stream' else 1)
        slots = tiles*parts if name=='split' else tiles+parts-1 if name=='stream' else 0
        assert max(m*k,n*k,m*n,slots*1024,tiles*steps,tiles*1024)<2**31-16
        for a in (x,w):
            assert a.is_contiguous() and a.data_ptr()%16==0 and a.is_cuda
            assert a.device.index==torch.cuda.current_device()
            assert a.dtype==(torch.float32 if kind<4 else torch.float16)
        self.x,self.w = x,w
        def target(t, shape):
            if t is None:
                return torch.full(shape,torch.nan,device=x.device,dtype=torch.float32)
            assert t.shape==shape and t.is_contiguous() and t.device==x.device and t.dtype==torch.float32
            return t
        self.y = target(out,(m,n))
        self.tmp = target(scratch,(slots,1024))
        self.args = (kind,x.data_ptr(),w.data_ptr(),self.y.data_ptr(),self.tmp.data_ptr(),m,n,k,parts)

    def __call__(self, repeat=1, phase=0):
        err = lib.run(*self.args,repeat,phase,torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f'CUDA error {err}')

def case(shape, names, exact=False, profile=False):
    m,n,k=shape
    def gen(d):
        if exact:
            return torch.randint(-2,3,(d,k),device='cuda').half()
        return (torch.randn((d,k),device='cuda')*k**(-0.25)).half()
    x,w=gen(m),gen(n)
    xf,wf=x.float(),w.float()
    ref=(xf.double()@wf.double().T).float()
    jobs, errors={},{}
    for key in names:
        name,_,count=key.partition('-')
        a,b=(xf,wf) if kinds.index(name)<4 else (x,w)
        f=Product(name,a,b,int(count or 1))
        f()
        err=float((f.y-ref).abs().max())
        assert err<= (0 if exact else 0.001), (shape,key,err)
        errors[key]=err
        jobs[key]=f
    if profile:
        f(24)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        f(32)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    if exact:
        return dict(shape=shape, errors=errors)
    funcs=dict(jobs)
    for key,f in jobs.items():
        if f.tmp.numel():
            funcs[key+'/compute']=lambda r,f=f:f(r,1)
            funcs[key+'/combine']=lambda r,f=f:f(r,2)
    samples=events(funcs,repeat=100 if m*n*k<=33554432 else 16)
    print(shape,med(samples),flush=True)
    return dict(shape=shape,errors=errors,bytes={key:f.tmp.numel()*4 for key,f in jobs.items()},
                samples_us=samples)

def trace():
    import json
    path=ROOT/'schedule.trace.json'
    x=torch.zeros((1,32768),device='cuda',dtype=torch.half)
    w=torch.zeros((256,32768),device='cuda',dtype=torch.half)
    jobs=[Product(k,x,w,p) for k,p in [('two',1),('split',8),('stream',73)]]
    for f in jobs:
        f(8)
    torch.cuda.synchronize()
    with torch.profiler.profile() as prof:
        for f in jobs:
            f()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    rec=sorted((a for a in json.loads(path.read_text())['traceEvents'] if a.get('cat')=='kernel'),
               key=lambda a:a['ts'])
    assert len(rec)==5
    save('schedule',shape=[1,256,32768], kernels=[
        [a['name'],a['args']['grid'],round(a['ts']-rec[0]['ts'],3),a['dur']] for a in rec])

if __name__=='__main__':
    torch.manual_seed(411)
    torch.backends.cuda.matmul.allow_tf32=False
    common=(128,512,512)
    if len(sys.argv)>1:
        if sys.argv[1]=='trace':
            trace()
        else:
            case(tuple(map(int,sys.argv[2:])) or common,[sys.argv[1]],profile=True)
    else:
        first=kinds[:6]
        checks=[case(s,first+['split-2','stream-7'],exact=True) for s in
                [(35,37,40),(64,64,64),(1,128,128)]]
        checks.append(case((33,45,39),first[:4],exact=True))
        data=[case(s,first) for s in [common,(1,512,512),(35,37,40),(33,4096,2048)]]
        cuts=[case(s,['two','split-2','split-8','split-32','stream-73','stream-144'])
              for s in [(1,256,32768),(1,4096,2048),(128,4096,2048)]]
        save('multiply',checks=checks,blocks=data,partitions=cuts)
