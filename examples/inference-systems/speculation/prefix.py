"""Factor the first cross-batch divergence at a COMMON committed prefix.
Replay the original inputs, never generate new upstream tokens. Local GPU, no timing.
"""
from itertools import product
from pathlib import Path
import sys
import json
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from pair import Group, Forward, load, AutoTokenizer

HOME=Path(__file__).resolve().parents[1]


def replay(net,data,method,flags):
    # Flags change batch membership in prefill, prior rounds and last forward.
    ids=[torch.tensor([x+[0]*data['limit']],device='cuda') for x in data['inputs']]
    groups=[Group.allocate(net,x) for x in ids]
    at=[len(x)-1 for x in data['inputs']]
    def members(flag):
        return range(4) if flag else (1,)
    if not flags[0]:
        Forward([(groups[i],0,at[i]) for i in (0,2,3)],"none")(net)
    Forward([(groups[i],0,at[i]) for i in members(flags[0])],"none")(net)
    trace=data['cases']['0,1,2,3'][method]['trace']
    n=4 if method=='base0' else 2
    emitted=[]
    for j,batch in enumerate(trace[:n+1]):
        for i,item in enumerate(batch):
            seq=[data['inputs'][i][-1] if not j else trace[j-1][i]['emit'][-1],*item['draft']]
            ids[i][0,at[i]:at[i]+len(seq)]=torch.tensor(seq,device='cuda')
        current=j==n
        # Other requests need valid histories even when the valley ran alone.
        # Fill them in a separate call if the joint batch is deferred.
        flag=flags[2 if current else 1]
        def segment(i):
            return groups[i],at[i],at[i]+1+len(batch[i]['draft'])
        if not flag and not current:
            Forward([segment(i) for i in (0,2,3)],"none")(net)
        z=Forward([segment(i) for i in members(flag)],"all")(net)
        if current:
            assert emitted==data['cases']['1'][method]['output'][0][:4]
            assert ids[1][0,:at[1]+1].tolist()==data['inputs'][1]+emitted
            assert batch[1]['draft']==data['cases']['1'][method]['trace'][j][0]['draft']
            offset=1+len(batch[0]['draft']) if flag else 0
            # The append-only committed prefix is untouched by the last call.
            return z[offset].float(),groups[1].store[:,:,:,:,:at[1],:].contiguous()
        emitted.extend(batch[1]['emit'])
        at=[item['kv'] for item in batch]


@torch.inference_mode()
def capture(folder,data):
    net,_,info=load(folder)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    out=dict(meta={k:info[k] for k in ("device","torch","cuda","revision","transformers")},
             prefix=data['cases']['1']['base0']['output'][0][:4],rows={})
    out["prefix_text"]=tok.decode(out["prefix"])
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for method in ['base0','model3']:
            rows={}
            for flags in product([0,1],repeat=3):
                z,past=replay(net,data,method,flags)
                assert torch.isfinite(z).all() and torch.isfinite(past).all()
                if not any(flags):
                    ref=z
                    old=past
                n=len(data['inputs'][1])-1
                changes=(past!=old)
                initial=changes[:,:,:,:,:n].flatten(1).sum(1).tolist()
                append=changes[:,:,:,:,n:].flatten(1).sum(1).tolist()
                order=z.argsort(descending=True,stable=True)[:5].tolist()
                tv=float((z.double().softmax(0)-ref.double().softmax(0)).abs().sum()/2)
                rows["".join(map(str,flags))]=dict(
                    top=order[0],text=tok.decode([order[0]]),tv=tv,
                    prefill_kv_differences=initial,added_kv_differences=append,
                    scores=[[i,float(z[i])] for i in order],
                    diff_count=int((z!=ref).sum()))
            out['rows'][method]=rows
    return out


if __name__=='__main__':
    data=json.loads((HOME/"results/speculation/pair.json").read_text())
    print(json.dumps(capture(Path(sys.argv[1]),data),ensure_ascii=False,indent=2,allow_nan=False))
