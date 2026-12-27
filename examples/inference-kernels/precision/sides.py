"""Replay the same down projections with one or both operands encoded.
Four arms use FP16 matmul and one uses W8A8. Separate KV interventions
isolate the storage axis and update order, with original projections.
"""
import json
from pathlib import Path
import os
import sys
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from history import sealed, unpacked
from bench import rel
from quality import (CAL, REV, device, qm, ops, quant8, scale, text, tv,
                     summary, vllm, transformers)


@torch.inference_mode()
def run(source):
    reference=json.loads(Path(source).read_text())
    env=device(3539,5400)
    assert env['sm']==[8,9] and transformers.__version__=='4.57.3' and vllm.__version__=='0.11.2'
    assert reference['rev']==REV
    torch.backends.cuda.matmul.allow_tf32=False
    root=os.environ['Q3']
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    net=qm.Qwen3ForCausalLM.from_pretrained(root,local_files_only=True,dtype=torch.float16,
                                             attn_implementation='eager').eval().cuda()
    def execute(ids):
        return net(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,0].float()
    def capture(m,args):
        amp=args[0].flatten(0,1).abs().amax(0).float()
        diag[m]=scale(amp,m.weight,.5)
    diag={}
    proj=[l.mlp.down_proj for l in net.model.layers]
    hooks=[m.register_forward_pre_hook(capture) for m in proj]
    execute(text(tok,[(s+' ')*3 for s in CAL]))
    for h in hooks:
        h.remove()
    assert len(diag)==len(proj)==28

    # All arms use the same two initial FP16 conversions. Recreate one weight at
    # a time to avoid storing several copies of all 28 projections.
    captured={}
    trace=[]
    def run_case(ids,mode,inspect):
        def change(m):
            def apply(x):
                d=diag[m]
                a=(x.reshape(-1,6144)/d).half()
                b=(m.weight*d).half()
                if mode in ('x','both','device'):
                    aq,sa,_=ops.scaled_int8_quant(a)
                    a=(aq.float()*sa).half()
                if mode in ('w','both','device'):
                    bq,sb=quant8(b)
                    b=(bq.float()*sb).half()
                if inspect and mode=='both':
                    captured[m]=(aq,sa)
                if mode=='device':
                    y=ops.cutlass_scaled_mm(aq,bq.T,sa,sb.flatten(),torch.float16)
                    if inspect:
                        old,sc=captured.pop(m)
                        trace.append(dict(layer=len(trace),changed=int((old!=aq).sum()),
                                scales=int((sc!=sa).sum()),elements=aq.numel(),
                                same_input=rel(y,F.linear(a,b))))
                else:
                    y=F.linear(a,b)
                return y.view(*x.shape[:-1],2048)
            return apply
        saved={m:m.forward for m in proj}
        try:
            for m in proj:
                m.forward=change(m)
            return execute(ids)
        finally:
            for m in proj:
                m.forward=saved[m]

    def read(ids,mode):
        # Keep the causal prefix exact. Change only the final row of attention.
        original=qm.eager_attention_forward
        def swap(module,q,k,v,*args,**kw):
            out,scores=original(module,q,k,v,*args,**kw)
            if mode=='post':
                a,b=sealed(k,v)
            else:
                a,b=sealed(k[:,:,:-1],v[:,:,:-1])
                if mode=='long':
                    b=unpacked(v[:,:,:-1],'channel')
                a=torch.cat([a,k[:,:,-1:]],dim=2)
                b=torch.cat([b,v[:,:,-1:]],dim=2)
                if mode=='key':
                    b=v
                if mode=='value':
                    a=k
            other,_=original(module,q,a,b,*args,**kw)
            out[:,-1]=other[:,-1]
            return out,scores
        try:
            qm.eager_attention_forward=swap
            return execute(ids)
        finally:
            qm.eager_attention_forward=original

    result=dict(rev=REV,env=env,batches=[],trace=trace)
    for item in reference['batches']:
        if item['seed']<4900:
            continue
        ids=torch.tensor(item['ids'],device='cuda')
        target=torch.tensor(item['target'],device='cuda')
        base=execute(ids)
        rows={k:run_case(ids,k,item['seed']==4931) for k in ('scaled','x','w','both','device')}
        rows.update({k:read(ids,k) for k in ('key','value','kv','post','long')})
        all_scores={k:summary(v,base,target) for k,v in rows.items()}
        matched=(summary(base,base,target)==item['rows']['base']
                 and all_scores['device']==item['rows']['w8']
                 and all_scores['kv']==item['rows']['kv'])
        def distance(i,j):
            return tv(rows[i].softmax(1),rows[j].softmax(1)).tolist()
        result['batches'].append(dict(seed=item['seed'],target=item['target'],
            matched=matched,rows=all_scores,
            vs_scaled={k:distance(k,'scaled') for k in ('scaled','x','w','both','device')},
            vs_kv={k:distance(k,'kv') for k in ('key','value','kv','post','long')},
            device_vs_restored=distance('device','both')))
    assert len(trace)==28 and not captured
    result['peak_MiB']=torch.cuda.max_memory_allocated()>>20
    return result


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1] if len(sys.argv)>1 else Path(__file__).parent/'results'/'quality.json')))
