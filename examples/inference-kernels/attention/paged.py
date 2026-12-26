"""NHD. One key/value producer, page lookup vs gather and compute."""
from kernels import update, finish, triton, tl
from pool import *


@triton.jit
def paged(Q,KV,Y,Z,Row,Base,Ptr,Map,INDIRECT:tl.constexpr,
          WINDOW:tl.constexpr,GLOBAL:tl.constexpr,BIAS:tl.constexpr,
          M:tl.constexpr,N:tl.constexpr,DIM:tl.constexpr):
    b,h,t=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    first=tl.load(Row+b)
    rows=tl.load(Row+b+1)-first
    if t*M>=rows:
        return
    base=tl.load(Base+b)
    length=tl.load(Base+b+1)-base
    i=t*M+tl.arange(0,M)
    pos=length-rows+i
    d=tl.arange(0,DIM)
    ri=(first+i)*16+h
    q=tl.load(Q+ri[:,None]*DIM+d[None,:],i[:,None]<rows,0.)
    m=tl.full((M,),-float("inf"),tl.float32)
    den=tl.zeros((M,),tl.float32)
    num=tl.zeros((M,DIM),tl.float32)
    # Iterate over the union of aligned prefix and window tiles, with no overlap.
    end=tl.minimum(length,length-rows+(t+1)*M)
    count=tl.cdiv(end,N)
    begin=0
    head=0
    if WINDOW:
        head=tl.minimum(count,tl.cdiv(GLOBAL,N))
        left=tl.maximum(0,length-rows+t*M-WINDOW+1)
        begin=tl.maximum(head,left//N)
    for a in range(head+count-begin):
        tile=tl.where(a<head,a,a+begin-head)
        j=tile*N+tl.arange(0,N)
        if INDIRECT:
            page=tl.load(Map+tl.load(Ptr+b)+j//16,j<length,0)
            start=page*2*16*8+(j%16)*8
            voff=16*8*DIM
        else:
            start=(base+j)*2*8
            voff=8*DIM
        off=(start[:,None]+h//2)*DIM+d[None,:]
        k=tl.load(KV+off,j[:,None]<length,0.)
        v=tl.load(KV+off+voff,j[:,None]<length,0.)
        score=tl.dot(q,tl.trans(k))*(1./tl.sqrt(float(DIM)))
        delta=pos[:,None]-j[None,:]
        visible=(delta>=0)&(j[None,:]<length)
        if WINDOW:
            visible &= (delta<WINDOW)|(j[None,:]<GLOBAL)
        if BIAS:
            score-=delta*(1./256.)
        logit=tl.where(visible,score*1.4426950408889634,-float('inf'))
        m,den,num=update(logit,v,m,den,num)
    y,z=finish(m,den,num)
    tl.store(Y+ri[:,None]*DIM+d[None,:],y,i[:,None]<rows)
    tl.store(Z+ri,z,i<rows)


class Direct:
    def __init__(self,pool,q,rows,w=0,g=0,bias=False):
        assert sum(rows)==len(q) and q.shape[1:]==(16,128) and q.is_contiguous()
        self.pool=pool
        self.q=q
        self.ptr=integers([0,rows[0],sum(rows)])
        self.y=torch.empty_like(q)
        self.z=torch.empty(q.shape[:2],device=q.device)
        self.grid=(2,HQ,triton.cdiv(max(rows),32))
        self.opts=(w,g,bias,32,64,128)
        self.pages=pool.slots//16
        self.offset=pool.slots%16
        self.buf=self.gather()

    def gather(self):
        return self.pool.data[self.pages,:,self.offset]

    def run(self,how='direct'):
        p=self.pool
        data={'direct':lambda:p.data,'gather':self.gather,'ready':lambda:self.buf}[how]()
        paged[self.grid](self.q,data,self.y,self.z,self.ptr,p.key,p.end,p.ids,
                         how=='direct',*self.opts,num_warps=4,num_stages=2)
        return self.y,self.z


def check(src,rows,extra=0):
    p=Pool(src,extra=extra)
    q=p.queries(rows)
    ref,l=p.oracle(q,rows)
    d=Direct(p,q,rows)
    y,z=d.run()
    assert diff(y,ref)<.025 and diff(z.double()*math.log(2),l)<1e-4
    first=y.clone()
    for mode in ('ready','gather'):
        assert torch.equal(d.run(mode)[0],first)
    other=Pool(src,'linear',extra)
    swapped=Direct(other,q,rows)
    assert torch.equal(swapped.run()[0],first)
    times=sample({c:graph(lambda:d.run(c)) for c in ('direct','ready','gather')}|
                 {'indexing':graph(d.gather),'linear':graph(swapped.run)})
    return dict(rows=rows,lengths=p.ns,error=diff(first,ref),lse=diff(z.double()*math.log(2),l),
                median=med(times),samples=times,slots_wall=wall(p.indices))


def successor(src):
    p=Pool(src)
    fresh=Pool(src,extra=1)
    q=fresh.queries([1,1])
    target,_=fresh.oracle(q,[1,1])
    # Reuse the SAME previous storage. Corrupt one future K,V destination only.
    saved=p.data.clone()
    fresh.data=p.data
    op=Direct(fresh,q,[1,1])
    def append(wrong):
        p.data.copy_(saved)
        for b in range(2):
            dest=fresh.pages[b][-1]
            owner=1-b if wrong else b
            p.data[dest,:,1]=fresh.kv[owner][LEN[owner]]
        return op.run()[0].clone()
    bad=append(True)
    good=append(False)
    assert diff(good,target)<.025 and diff(bad,good)>0
    return dict(correct=diff(good,target),cross=diff(bad,target),changed=int((bad!=good).sum()))


@torch.inference_mode()
def main():
    model='--model' in sys.argv
    preflight(4608 if model else 1000)
    src=states(model)
    results=[check(src,r) for r in ([1,3],[3,1],[65,193])]
    p=Pool(src)
    q=p.queries([1,3])
    ref,_=p.oracle(q,[3,1])
    old=Direct(p,q,[1,3]).run()[0]
    save('qwen_pages' if model else 'pages',tests=results,next=successor(src),
         wrong_group=diff(old,ref))


if __name__=='__main__':
    main()
