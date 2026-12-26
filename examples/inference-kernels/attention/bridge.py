"""Optional: add the ch. 50 and ch. 9 readers via XFER. No changes to the engine."""
from measure import *
from kernels import Split
from paged import paged, integers, LEN
from plan import Base,experiment
from types import SimpleNamespace
import os, copy, random
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa

sys.path.insert(0,os.environ['XFER'])
from capture_dense import Forward, Group, load, tokens, fill
from engine.device_pages import Store, Batch, append


def distance(a,b):
    p,q=a.double().softmax(-1),b.double().softmax(-1)
    return dict(max=diff(a,b),tv=(p-q).abs().sum(-1).max().item()/2,
                changed=int((p.argmax(-1)!=q.argmax(-1)).sum()))


def smol():
    net=load(Path(os.environ['SMOL']))
    g=Group.allocate(net,tokens(0,8,2177))
    fill(net,g,2176,256)
    layers=[]
    def test(mode):
        def fn(layer,q,k,v):
            ks,vs=g.store[layer].unbind()
            ks[:,:,2176].copy_(k)
            vs[:,:,2176].copy_(v)
            def calc(a,b):
                return sdpa(q[a:b,:,None,:],ks[a:b],vs[a:b],enable_gqa=True).squeeze(2)
            if mode=='fixed':
                y=calc(0,8)
                split=torch.cat((calc(0,4),calc(4,8)))
                own=Split(q.contiguous(),ks,vs,5)()
                layers.append(dict(layer=layer,regroup=int((y!=split).sum()),
                                   own=int((y!=own).sum()),max=diff(y,own)))
            elif mode=='regroup':
                y=torch.cat((calc(0,4),calc(4,8)))
            else:
                y=Split(q.contiguous(),ks,vs,5)()
            return y.reshape(8,-1)
        return Forward([(g,2176,2177)],paged=fn)(net)
    ref=test('fixed')
    save('smol',layers=layers,regroup=distance(ref,test('regroup')),own=distance(ref,test('own')))


def qwen():
    from layer import get,IDS
    net,*_=get()
    trial=experiment()
    work=torch.empty(64*2**20,device='cuda',dtype=torch.uint8)
    prompts=[[IDS[(i if b==0 or i<16 else 3*i+5)%len(IDS)] for i in range(n+1)]
             for b,n in enumerate(LEN)]
    initial=Store(net,torch.randperm(257,generator=torch.Generator().manual_seed(912)).tolist())
    initial.pool.open(0)
    append(net,initial,work,[0],[prompts[0][:16]])
    initial.pool.fork(0,1)
    for b,end in enumerate((1024,3070)):
        for t in range(16,end,256):
            append(net,initial,work,[b],[prompts[b][:min(t+256,end)]],projection='none')

    class Adapter(Batch):
        def plan(self):
            if self.mode=='trial':
                self.op=trial(work,'NHD',backend='fa2')
            if self.mode=='own':
                self.base=integers([0,self.spans[0][2],sum(n for _,_,n in self.spans)])
                self.y=torch.empty((sum(n-s for _,s,n in self.spans),16,128),
                                   device='cuda',dtype=torch.bfloat16)
                self.z=torch.empty(self.y.shape[:2],device='cuda')
            else:
                super().plan()
        def read(self,layer,query):
            if self.mode!='own':
                return super().read(layer,query)
            assert query.is_contiguous() and max(n-s for _,s,n in self.spans)<=32
            paged[(2,16,1)](query,layer,self.y,self.z,self.args[0],self.base,self.args[1],
                            self.args[2],True,0,0,False,32,64,128,num_warps=4,num_stages=2)
            return self.y

    def prepare(store,mode,extra):
        spans=[]
        tables=[]
        for b,n in enumerate(LEN):
            t=n+extra
            start=store.pool.current(b).length
            tables.append(store.pool.reserve(b,t-start,store.copy))
            spans.append((SimpleNamespace(ids=integers(prompts[b][:t])[None].long()),start,t))
        Adapter.mode=mode
        op=Adapter(store,spans,tables,work,direct=mode!='gather')
        op.mode=mode
        fwd=Forward(spans,paged=op)
        def commit():
            torch.cuda.synchronize()
            for b,table in enumerate(tables):
                store.pool.finish(b,table)
        return lambda:fwd(net),commit
    # No workspace reuse between preparation and the last consumer.
    if '--cross' in sys.argv:
        store=Store(net,initial.pool.order)
        pairs={}
        for writer in ('auto','trial'):
            for reader in ('auto','trial'):
                store.pool=copy.deepcopy(initial.pool)
                store.kv.copy_(initial.kv)
                for i,key in enumerate((writer,reader)):
                    f,commit=prepare(store,key,i)
                    logits=f()
                    commit()
                pairs[writer+'_'+reader]=logits
        ref=pairs['auto_auto']
        save('cross',pairs={k:[distance(x[None],y[None]) for x,y in zip(ref,z)]
                           for k,z in pairs.items()},
             same_reader={k:distance(pairs['auto_'+k],pairs['trial_'+k]) for k in ('auto','trial')})
        return
    modes=['auto','trial','own','gather']
    results={}
    times={key:[] for key in modes}
    store=Store(net,initial.pool.order)
    def reset():
        store.pool=copy.deepcopy(initial.pool)
        store.kv.copy_(initial.kv)
    for key in modes:
        reset()
        values=[]
        for i in [0,1]:
            f,commit=prepare(store,key,i)
            values.append(f())
            commit()
        if key=='auto':
            base=values
        results[key]=[distance(a,b) for a,b in zip(base,values)]
    rng=random.Random(42)
    for _ in range(9):
        rng.shuffle(modes)
        for key in modes:
            reset()
            f,commit=prepare(store,key,0)
            # Preparation and reset excluded. Same committed history, overwrite the same slots.
            times[key]+=wall(f,1)
            commit()
    print(results,med(times))
    save('bridge',steps=results,wall_us=times,median=med(times),peak=torch.cuda.max_memory_allocated())


if __name__=='__main__':
    with torch.inference_mode():
        if sys.argv[1]=='qwen':
            preflight(5500)
            qwen()
        else:
            assert sys.argv[1]=='smol'
            preflight(3200)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                smol()
