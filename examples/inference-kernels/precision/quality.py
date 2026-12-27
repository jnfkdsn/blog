"""Single-factor interventions in a local Qwen3 checkpoint. No network or model writes."""
import json
import math
import os
import random
import sys
import torch
import torch.nn.functional as F
import transformers
from transformers.models.qwen3 import modeling_qwen3 as qm
from transformers import AutoTokenizer
from linear import marlin, encode, quant8, ops, vllm
from bench import device, kernels, rel
from history import sealed, unpacked

REV='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
FREE=['There are three main differences between a compiler and an interpreter. First,',
      'The first step in making a good vegetable soup is',
      '请简要解释为什么天空呈现蓝色。答：',
      'def mean(values):\n    """Arithmetic mean."""\n    ']
CAL=['a train travels through a tunnel','打印一本书要用许多纸','int i = 4; return i + 8;',
     'select uid from users where uid > 0','Conservation of energy relates',
     'The most common unit of length is','Un chat dort sur le canapé.',
     'Calculate the mean of two vectors.']
WIDTH=97


def text(tok, prompts):
    pad=tok.encode('Read the following text carefully. '*32,add_special_tokens=False)
    xs=[]
    for prompt in prompts:
        seq=tok.encode(prompt,add_special_tokens=False)
        assert 0<len(seq)<=WIDTH
        xs.append((pad+seq)[-WIDTH:])
    return torch.tensor(xs,device='cuda')


def jobs(tok,seed):
    rng=random.Random(seed)
    prompts,answers=[],[]
    for t in range(8):
        if seed >= 4900:
            left,right='ABCDEF','PQRSTU'
            route=rng.sample(range(6),6)
            digits=rng.sample(range(10),6)
            first=', '.join(f'{c}->{right[j]}' for c,j in zip(left,route))
            second=', '.join(f'{c}={n}' for c,n in zip(right,digits))
            t=rng.randrange(6)
            prompts.append(f'Follow both tables. {first}. {second}. Final digit for {left[t]}=')
            answers.append(digits[route[t]])
            continue
        cards=list('ABCDEFGH')
        deck=rng.sample(range(10),8)
        record=', '.join(f'{c}={v}' for c,v in zip(cards,deck))
        target=rng.randrange(8)
        prompts.append(f'Use the table. {record}. According to the table, {cards[target]}=')
        answers.append(deck[target])
    digits=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
    assert all(len(t)==1 for t in digits)
    return text(tok,prompts),torch.tensor([digits[i][0] for i in answers],device='cuda')


def tv(p,q):
    return (p-q).abs().sum(-1)/2


def summary(logits,ref,target):
    p,q=logits.softmax(1),ref.softmax(1)
    ids=logits.argmax(-1)
    nll=F.cross_entropy(logits,target,reduction='none')
    assert torch.isfinite(nll).all()
    return dict(top=ids.tolist(),tv=tv(p,q).tolist(),nll=nll.tolist(),
                margin=(p.topk(2).values @ torch.tensor([1.,-1.],device='cuda')).tolist())


def partial(x,w,quant):
    # Two local partial sums. Model transfer of values only, no communication.
    u,v=x.chunk(2,dim=-1)
    a,b=w.chunk(2,dim=-1)
    def send(z):
        if not quant:
            return z
        c,s=quant8(z)
        return (c.float()*s).half()
    return send(F.linear(u,a))+send(F.linear(v,b))


def scale(cal,w,alpha):
    return cal.clamp_min(1e-5).pow(alpha)/w.float().abs().amax(0).clamp_min(1e-5).pow(1-alpha)


def smooth(x,w,cal):
    # Return every error with the original FP32 product as the common denominator.
    x=x.float()
    w=w.float()
    ref=x@w.T
    rows={}
    for alpha in [None,0.,.25,.5,.75,1.]:
        d=torch.ones_like(cal) if alpha is None else scale(cal,w,alpha)
        a,b=x/d,w*d
        aq,sa=quant8(a)
        bq,sb=quant8(b)
        ah,bh=aq.float()*sa,bq.float()*sb
        peak=(cal/d).amax()
        static=(a*127/peak).round().clamp(-127,127)*peak/127
        # Actual implementation has additional FP16 boundaries.
        dev,ss,_=ops.scaled_int8_quant(a.half())
        wt,ws=quant8(b.half())
        actual=ops.cutlass_scaled_mm(dev,wt.T,ss,ws.flatten(),torch.float16)
        rows[str(alpha)]=dict(orig=rel(a@b.T,ref),x=rel(ah@b.T,ref),w=rel(a@bh.T,ref),
            both=rel(ah@bh.T,ref),device=rel(actual,ref),static=rel(static@bh.T,ref),
            clip=int((a.abs()>peak).sum()),peak=peak.item(),test=a.abs().max().item())
    return dict(rows=rows,shape=list(x.shape),maxima=[v.item() for v in
                (cal.median(),cal.max(),x.abs().amax(0).median(),x.abs().max())])


def axis_probe(q,k,v):
    # Shape [B,H,T,D], RoPE already applied. All 96 old positions are visible.
    q=q[:,:,-1:].float()
    k,v=k[:,:,:-1],v[:,:,:-1]
    def weights(t):
        return (q@t.float().repeat_interleave(2,1).transpose(-2,-1)/math.sqrt(q.size(-1))).softmax(-1)
    def out(p,t):
        return p@t.float().repeat_interleave(2,1)
    p=weights(k)
    gold=out(p,v)
    data={}
    for axis in ('time','channel'):
        for name,t in [('k',k),('v',v)]:
            z=unpacked(t,axis)
            a=weights(z) if name=='k' else p
            y=out(a,v if name=='k' else z)
            data[name+'_'+axis]=dict(state=rel(z,t),tv=tv(p,a).mean().item(),output=rel(y,gold),
                 head=(torch.linalg.vector_norm(y-gold,dim=(0,2,3))/torch.linalg.vector_norm(gold,dim=(0,2,3))).tolist())
    return data


def sample_trace(tok,forward,mode,prompt,draws):
    seq=tok.encode(prompt,add_special_tokens=False)
    ids=[]
    for u in draws:
        inputs=torch.tensor([seq+ids],device='cuda')
        logits=forward(inputs,mode)[0]
        if u is None:
            j=int(logits.argmax())
        else:
            c=logits.double().softmax(-1).cumsum(0)
            j=int(torch.searchsorted(c,u))
        ids.append(j)
        if j==tok.eos_token_id or j==151643:
            break
    return dict(ids=ids,text=tok.decode(ids))


@torch.inference_mode()
def run():
    env=device(3539,5400)
    assert env['sm']==[8,9] and transformers.__version__=='4.57.3' and vllm.__version__=='0.11.2'
    torch.backends.cuda.matmul.allow_tf32=False
    path=os.environ['Q3']
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    net=qm.Qwen3ForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float16,
                                              attn_implementation='eager').eval().cuda()
    layers=net.model.layers
    assert len(layers)==28 and net.lm_head.weight.data_ptr()==net.model.embed_tokens.weight.data_ptr()
    proj=[l.mlp.down_proj for l in layers]
    def raw(x):
        return net(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,0].float()
    cal={}
    handles=[m.register_forward_pre_hook(lambda m,a,i=i:
             cal.update({i:a[0].view(-1,6144).abs().amax(0).float()})) for i,m in enumerate(proj)]
    raw(text(tok,[(p+' ')*3 for p in CAL]))
    for h in handles:
        h.remove()
    w4, w8=[],[]
    for i,m in enumerate(proj):
        w=m.weight
        c,s=encode(w)
        w4.append(marlin(c,s))
        d=scale(cal[i],w,.5)
        b,sb=quant8((w*d).half())
        w8.append((d,b,sb))
    del c,s
    print('prepared',torch.cuda.max_memory_allocated()>>20,file=sys.stderr,flush=True)
    xs,ys=jobs(tok,3900)
    ref=raw(xs)
    local,activation,kv,trace={},{},{},{}
    def do8(i,x):
        d,b,sb=w8[i]
        a,sa,_=ops.scaled_int8_quant((x/d).half())
        return ops.cutlass_scaled_mm(a,b.T,sa,sb.flatten(),torch.float16)
    def replay(m,a,i):
        x=a[0].reshape(-1,6144)
        z=x.float()@m.weight.float().T
        c,s=encode(m.weight)
        rounded=((c.view(2048,48,128)-8).half()*s[...,None]).view_as(m.weight)
        gold=x.float()@rounded.float().T
        y=w4[i](x)
        local[i]=dict(w4=rel(y,z),execution=rel(y,gold),int8=rel(do8(i,x),z))
        if i in (0,13,27):
            activation[i]=smooth(x,m.weight,cal[i])
        if i==13:
            trace['marlin']=kernels(lambda:w4[i](x))
            trace['int8']=kernels(lambda:do8(i,x))
    hooks=[m.register_forward_pre_hook(lambda m,a,i=i:replay(m,a,i)) for i,m in enumerate(proj)]
    orig=qm.eager_attention_forward
    def collect(module,q,k,v,*a,**kw):
        if module.layer_idx in (0,13,27):
            kv[module.layer_idx]=axis_probe(q,k,v)
        return orig(module,q,k,v,*a,**kw)
    qm.eager_attention_forward=collect
    try:
        assert torch.equal(raw(xs),ref)
    finally:
        qm.eager_attention_forward=orig
        for h in hooks:
            h.remove()
    def forward(tokens,mode,chosen=None):
        def at(module,q,k,v,*a,**kw):
            out,score=orig(module,q,k,v,*a,**kw)
            assert q.size(2)==WIDTH
            ka,va=sealed(k[:,:,:-1],v[:,:,:-1])
            ka=torch.cat((ka,k[:,:,-1:]),2)
            va=torch.cat((va,v[:,:,-1:]),2)
            other,_=orig(module,q,ka,va,*a,**kw)
            # Past outputs stay exact. Only the last query consumes the changed cache.
            out[:,-1]=other[:,-1]
            return out,score
        def apply(i,x):
            if mode=='w4':
                return w4[i](x)
            if mode=='w8':
                return do8(i,x)
            return partial(x,proj[i].weight,mode=='send')
        def hook(i):
            def fn(x):
                return apply(i,x.reshape(-1,6144)).reshape(*x.shape[:-1],2048)
            return fn
        active=range(len(proj)) if chosen is None else chosen
        saved={}
        try:
            if mode=='kv':
                qm.eager_attention_forward=at
            elif mode!='base':
                assert mode in ('w4','w8','split','send')
                for i in active:
                    saved[i]=proj[i].forward
                    proj[i].forward=hook(i)
            return raw(tokens)
        finally:
            for i,f in saved.items():
                proj[i].forward=f
            qm.eager_attention_forward=orig
    # Rank single-layer swaps by their effect on the last distribution, before testing.
    singles=[]
    for i in range(28):
        singles.append(summary(forward(xs,'w4',[i]),ref,ys))
    ranked=sorted(range(28),key=lambda i: -sum(singles[i]['tv']))
    keep=ranked[:3]
    print('keep',keep,file=sys.stderr,flush=True)
    result=dict(env=env,rev=REV,transformers=transformers.__version__,vllm=vllm.__version__,
                local=local,activation=activation,axes=kv,kernels=trace,keep=keep,
                singles=singles,diagnostic=ys.tolist(),batches=[],free=[])
    for seed in (3900,3901,3902,3903,3904,4931,4932,4933,4934,4935):
        x,y=jobs(tok,seed)
        base=raw(x)
        rows={m:base if m=='base' else forward(x,m) for m in ('base','w4','w8','kv','split','send')}
        for name,exclude in [('keep',keep),('first',[0,1,2])]:
            rows[name]=forward(x,'w4',[i for i in range(28) if i not in exclude])
        result['batches'].append(dict(seed=seed,target=y.tolist(),ids=x.tolist(),
            rows={m:summary(z,base,y) for m,z in rows.items()},
            send_split=tv(rows['send'].softmax(1),rows['split'].softmax(1)).tolist()))
    draws=[random.Random(104+i).random() for i in range(16)]
    for prompt in FREE:
        masks={}
        for label,d in [('greedy',[None]*16),('sample',draws)]:
            masks[label]={m:sample_trace(tok,forward,m,prompt,d) for m in ['base','w4']}
        g=masks['greedy']
        for t,(a,b) in enumerate(zip(g['base']['ids'],g['w4']['ids'])):
            if a==b:
                continue
            prefix=tok.encode(prompt,add_special_tokens=False)+g['base']['ids'][:t]
            x=torch.tensor([prefix],device='cuda')
            p,q=[forward(x,m)[0].softmax(-1) for m in ('base','w4')]
            assert (int(p.argmax()),int(q.argmax()))==(a,b)
            top=p.topk(2).values
            masks['fork']=dict(step=t,p=p[[a,b]].tolist(),q=q[[a,b]].tolist(),
                gap=float(top[0]-top[1]),tv=float(tv(p,q)))
            break
        result['free'].append(dict(prompt=prompt,**masks))
    result['uniform']=draws
    result['peak_MiB']=torch.cuda.max_memory_allocated()>>20
    return result


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False))
