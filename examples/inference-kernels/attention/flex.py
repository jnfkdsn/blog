"""Physical K axis with a logical sliding window, global prefix and position bias."""
from paged import *
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

ROWS=(128,256)
WIDTH,GLOBAL=385,16
QSIZE,KSIZE=384,4224


def layout(p,clean=True):
    # Physical order unchanged. Two separate contiguous planes, seven extra pages.
    x=torch.nn.functional.pad(p.data,(0,0,0,0,0,0,0,0,0,7))
    if clean:
        x=x.nan_to_num()
    return [t.reshape(KSIZE,HK,D).transpose(0,1)[None] for t in x.transpose(0,1).contiguous()]


def inverse(p):
    m=[[-1]*264 for _ in range(2)]
    for b,pages in enumerate(p.pages):
        for j,page in enumerate(pages):
            m[b][page]=j
    return integers(m)


def rules(table,width):
    def coordinates(i,t):
        a=i<128
        logical=table[(~a).to(torch.int64),t//16]*16+t%16
        pos=torch.where(a,i+897,i+2689)
        return logical,pos-logical

    def visible(b,h,i,t):
        j,delta=coordinates(i,t)
        return (j>=0)&(delta>=0)&((delta<width)|(j<GLOBAL))

    def relative(score,b,h,i,t):
        j,delta=coordinates(i,t)
        return score-delta/256.

    def dense(score,b,h,i,t):
        return torch.where(visible(b,h,i,t),relative(score,b,h,i,t),-float('inf'))
    return visible,relative,dense


def case(source,run,order,width=WIDTH,old=None):
    p=Pool(source,order=order)
    q=p.queries(ROWS)
    ref,l=p.oracle(q,ROWS,width,GLOBAL,True)
    d=Direct(p,q,ROWS,width,GLOBAL,True)
    assert diff(d.run()[0],ref)<.02
    table=inverse(p)
    visible,relative,dense=rules(table,width)
    build=lambda:create_block_mask(visible,1,1,QSIZE,KSIZE,device='cuda',BLOCK_SIZE=128)
    mask=build()
    q4=q.transpose(0,1)[None]
    k,v=layout(p)
    def apply(kk,vv,bm):
        return run(q4,kk,vv,score_mod=relative if bm is not None else dense,block_mask=bm,
                   enable_gqa=True,kernel_options={"BLOCK_M":32,"BLOCK_N":64,"num_stages":2})[0].transpose(0,1)
    sparse=lambda:apply(k,v,mask)
    all_pairs=lambda:apply(k,v,None)
    first=wall(sparse,1)+wall(all_pairs,1)
    y=sparse()
    errors=[diff(t,ref) for t in (y,all_pairs(),d.run()[0])]
    assert max(errors)<.02,errors
    stale=diff(apply(k,v,old),ref) if old is not None else None
    # In a partially active tile, 0 times an invalid NaN value can poison the dot.
    poisoned=int((~torch.isfinite(apply(*layout(p,False),mask))).sum())
    def summarize(i):
        return [int(x) for x in i.flatten().tolist()]
    counts=dict(full=summarize(mask.full_kv_num_blocks),partial=summarize(mask.kv_num_blocks))
    valid=visible(None,None,torch.arange(QSIZE,device='cuda')[:,None],torch.arange(KSIZE,device='cuda'))
    n=valid.view(3,128,33,128).sum((1,3))
    assert summarize((n==16384).sum(1))==counts['full']
    assert summarize(((n>0)&(n<16384)).sum(1))==counts['partial']
    calls={'direct':d.run,'index':build,'convert':lambda:layout(p),'sparse':sparse,'score':all_pairs}
    times=events({name:single(fn) for name,fn in calls.items()},repeat=8,rounds=9)
    print(order,width,counts,errors,poisoned,med(times),flush=True)
    return dict(width=width,order=order,counts=counts,matrix=n.tolist(),pairs=int(valid.sum()),
                errors=errors,poisoned=poisoned,stale=stale,initial_us=first,median=med(times),
                samples=times,build_us=wall(build),inverse_us=wall(lambda:inverse(p)),
                launch=launches(sparse),score_launch=launches(all_pairs)),mask


@torch.no_grad()
def main():
    preflight(1800)
    run=torch.compile(flex_attention,dynamic=False,fullgraph=True)
    src=states()
    linear,m=case(src,run,'linear')
    scatter,n=case(src,run,'scatter',old=m)
    narrow,_=case(src,run,'scatter',129,n)
    save('flex',linear=linear,scatter=scatter,narrow=narrow)


if __name__=='__main__':
    main()
