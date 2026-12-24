"""Frozen Qwen3 path probabilities. One forward per token prefix, no chat defaults."""
from pathlib import Path
import json
import sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from vocabulary import load_vocab, documents, compile_tokens, validate, allowed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure import load, AutoTokenizer
from engine.qwen3 import Forward,Group


def score(net,ids):
    group=Group.allocate(net,torch.tensor([ids],device='cuda'))
    logits=Forward([(group,0,len(ids))])(net)[0].double().cpu()
    if not torch.isfinite(logits).all():
        raise ValueError('invalid logits')
    return logits


def run_json(net,tok,vocab,eos):
    prompt='请按指定格式返回一个对象。句子是他说"好"，数是7。\n'
    context=tok.encode(prompt,add_special_tokens=False)
    machine=compile_tokens(list(documents()),vocab)
    trials=[]
    # Last trial forces the shorter spelling of the field delimiter only.
    for limit,force in [(9,False),(10,False),(13,False),(14,False),(20,False),(13,True)]:
        history=[]
        data=b''
        q=0
        trace=[]
        scores=[]
        for left in range(limit,0,-1):
            choices=sorted(allowed(machine,q,left,eos))
            if not choices:
                assert not history and limit==9
                break
            z=score(net,context+history)
            scores.append(z[choices].tolist())
            chosen=max(choices,key=lambda x:float(z[x]))
            if force and len(history)==2:
                assert history==[4913,99700] and 3252 in choices
                chosen=3252
            trace.append([q,left,choices,chosen,int(z.argmax())])
            history.append(chosen)
            if chosen==eos:
                validate(data)
                assert tok.decode(history[:-1],clean_up_tokenization_spaces=False).encode()==data
                break
            q=machine[0][q][chosen]
            data+=vocab[chosen]
        if history:
            assert history[-1]==eos
        trial=dict(limit=limit,history=history,text=data.decode(),trace=trace,scores=scores)
        if not force:
            trials.append(trial)
        else:
            forced=trial
    return dict(prompt=prompt,context=context,trials=trials,forced=forced)


def exact(net,tok,vocab,eos):
    # Include non-canonical segmentations. The context is tokenized only once.
    prompt="Say either Hi or Ho. Answer:"
    context=tok.encode(prompt,add_special_tokens=False)
    m=compile_tokens([b'Hi',b'Ho'],vocab)
    records=[]
    def walk(q,ids):
        z=score(net,context+ids)
        lps=z.log_softmax(-1)
        choices=sorted(allowed(m,q,3-len(ids),eos))
        assert choices
        row=dict(prefix=ids,allowed=choices,logp=lps[choices].tolist())
        records.append(row)
        for i in choices:
            if i==eos:
                assert tok.decode(ids,clean_up_tokenization_spaces=False) in ('Hi','Ho')
            else:
                walk(m[0][q][i],ids+[i])
    walk(0,[])
    return dict(prompt=prompt,context=context,eos=eos,rows=records)


@torch.inference_mode()
def main(directory):
    net,_,info=load(directory)
    tok=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    vocab,eos=load_vocab(directory)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        data=dict(meta={k:info[k] for k in ('device','revision','torch','cuda','transformers')},
                  field=run_json(net,tok,vocab,eos),words=exact(net,tok,vocab,eos))
    print(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
