"""FlashInfer 0.5.2, FA2 paged prefill only. Isolate a plan edit in ../runs."""
from pool import *
import flashinfer
from importlib.metadata import version
import inspect, importlib.util, textwrap, difflib

Base=flashinfer.BatchPrefillWithPagedKVCacheWrapper


def experiment():
    # Make one local copy of the installed Python method, keep the same native backend.
    assert version('flashinfer-python')=='0.5.2'
    source=textwrap.dedent(inspect.getsource(Base.plan))
    needle='    if fixed_split_size is None:\n        fixed_split_size = -1'
    assert source.count(needle)==1
    patched=source.replace(needle,needle+'''
        if (self._backend == "fa2" and not self.is_cuda_graph_enabled
                and not disable_split_kv and paged_kv_indices.numel() >= 128):
            fixed_split_size = 16''')
    name=ROOT/'local_plan.py'
    name.write_text(patched)
    (ROOT/'local_plan.diff').write_text(''.join(difflib.unified_diff(
        source.splitlines(True),patched.splitlines(True),'installed','experiment')))
    scope=importlib.util.spec_from_file_location('local_plan',name)
    mod=importlib.util.module_from_spec(scope)
    mod.__dict__.update({k:v for k,v in Base.plan.__globals__.items() if not k.startswith('__')})
    scope.loader.exec_module(mod)
    return type('Trial',(Base,),{'plan':mod.plan})


def metadata(op):
    # Private debugging layout of this one release, all offsets are in bytes.
    info=list(op._plan_info)
    assert len(info)==15 and info[3]==16
    def read(field,n):
        a=info[field]
        return op._int_workspace_buffer[a:a+4*n].view(torch.int32).tolist()
    count=info[0]
    return dict(tasks=count,cta=info[3],request=read(4,count),q_tile=read(5,count),
                kv_tile=read(6,count),merge=read(7,info[1]+1) if info[-1] else [],
                width=read(9,1)[0]//16 if info[-1] else None,split=bool(info[-1]),
                temp=16*count*info[3]*129*4 if info[-1] else 0)


def check(y,z,target):
    ref,l=target
    err=diff(y,ref)
    correct=diff(z.double()*math.log(2),l)
    assert err<.02 and correct<.01,(err,correct)
    return dict(y=err,lse=correct,bad_unit=diff(z,l))


def setup(op,p,rows,**opts):
    # Capture input preparation outside plan timing.
    args=(integers([0,rows[0],sum(rows)]),p.end,p.ids,p.tail,HQ,HK,D,PAGE)
    return lambda:op.plan(*args,causal=True,q_data_type=p.data.dtype,kv_data_type=p.data.dtype,**opts)


def execute(op,p,rows,q,ref,**opts):
    prepare=setup(op,p,rows,**opts)
    prepare()
    desc=metadata(op)
    call=lambda:op.run_return_lse(q,p.data)
    y,z=call()
    err=check(y,z,ref)
    actual=launches(call)
    assert len(actual)==1+int(desc['split'])
    return dict(plan=desc,errors=err,launch=actual,plan_us=wall(prepare),
                run_us=wall(call),pair_us=wall(lambda:(prepare(),call())),
                reuse_us=wall(lambda:(prepare(),[call() for _ in range(12)]),7))


def replay(cls,work,p,q,refs):
    op=cls(work,'NHD',backend='fa2',use_cuda_graph=True,qo_indptr_buf=integers([0]*3),
           paged_kv_indptr_buf=torch.empty_like(p.end),paged_kv_indices_buf=torch.empty_like(p.ids),
           paged_kv_last_page_len_buf=torch.empty_like(p.tail))
    setup(op,p,[1,3])()
    old=metadata(op)
    for _ in range(3):
        op.run_return_lse(q,p.data)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        y,z=op.run_return_lse(q,p.data)
    g.replay()
    a=check(y,z,refs[0])
    wrong=diff(y,refs[1][0])
    assert wrong>.05
    setup(op,p,[3,1])()
    new=metadata(op)
    g.replay()
    b=check(y,z,refs[1])
    try:
        setup(op,p,[3,1],fixed_split_size=16)()
    except RuntimeError as e:
        assert "new batch size should not exceed padded batch size" in str(e)
    else:
        raise AssertionError('Unexpected graph capacity')
    return dict(old=old,new=new,a=a,b=b,wrong=wrong,forced16_rejected=True)


@torch.inference_mode()
def main():
    preflight()
    assert torch.cuda.get_device_properties(0).multi_processor_count==24
    cls=experiment()
    src=states()
    p=Pool(src)
    q=p.queries([1,3])
    refs=[p.oracle(q,r) for r in [[1,3],[3,1]]]
    work=torch.empty(64*2**20,device='cuda',dtype=torch.uint8)
    base=Base(work,'NHD',backend='fa2')
    if '--wide' in sys.argv:
        rows=[9,1]
        x=p.queries(rows)
        result=execute(base,p,rows,x,p.oracle(x,rows),fixed_split_size=49)
        save('blocks',flashinfer=version('flashinfer-python'),test=result)
        return
    trial=cls(work,'NHD',backend='fa2')
    tests={}
    for key,op,opts in [('auto',base,{}),('trial',trial,{}),('whole',base,{'disable_split_kv':True})]:
        tests[key]=execute(op,p,[1,3],q,refs[0],**opts)
    # Identical query payload, intentionally change request boundaries.
    tests['changed']=execute(base,p,[3,1],q,refs[1])
    # A short prefix with the same physical page 0 and two different following pages.
    short=Pool(src)
    short.ns=(17,33)
    short.end=integers([0,2,5])
    short.ids=integers(short.pages[0][:2]+short.pages[1][:3])
    x=short.queries([1,3])
    target=short.oracle(x,[1,3])
    for key,op in [('short',base),('fallback',trial)]:
        tests[key]=execute(op,short,[1,3],x,target)
    assert tests['short']['plan']==tests['fallback']['plan']
    # Read the next position from the same pool, after writing each new K,V.
    nxt=Pool(src,extra=1)
    nxt.data=p.data
    for i,n in enumerate(LEN):
        p.data[p.pages[i][-1],:,1]=p.kv[i][n]
    x=nxt.queries([1,1])
    for key,op in [('next',base),('next_trial',trial)]:
        tests[key]=execute(op,nxt,[1,1],x,nxt.oracle(x,[1,1]))
    t=replay(cls,work,Pool(src),q,refs)
    save('plan',flashinfer=version('flashinfer-python'),tests=tests,replay=t)


if __name__=='__main__':
    main()
