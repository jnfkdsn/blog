"""Score moves and remaining states with Qwen3. No process model training or downloads."""
from pathlib import Path
import json
import sys

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from cards import LIMIT, prompt, propose, puzzles
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measure import load, AutoTokenizer
from engine.qwen3 import Group, Forward


def score(net, tokenizer, states, role):
    encode = lambda s:tokenizer.encode(s,add_special_tokens=False)
    inputs = []
    for state in sorted(states):
        text, options = prompt(state,role)
        ids = encode(text)
        labels = [encode(s) for s in options]
        assert all(len(z)==1 and ids+z==encode(text+s)
                   for s,z in zip(options,labels,strict=True))
        inputs.append((state,ids,[z[0] for z in labels]))
    inputs.sort(key=lambda item:len(item[1]))
    out = {}
    for start in range(0,len(inputs),16):
        batch = inputs[start:start+16]
        n = max(len(ids) for _,ids,_ in batch)
        # All padding lies strictly to the right of the selected causal row.
        x = torch.tensor([ids+[0]*(n-len(ids)) for _,ids,_ in batch], device="cuda")
        last = tuple(i*n+len(ids)-1 for i,(_,ids,_) in enumerate(batch))
        g = Group.allocate(net,x)
        z = Forward([(g,0,n)],last)(net)
        for (s,ids,columns), logits in zip(batch,z,strict=True):
            out[s] = dict(state=s,length=len(ids),columns=columns,logits=logits[columns].float().tolist())
    return out


@torch.inference_mode()
def run(weights, output):
    net,_,meta = load(weights)
    tok = AutoTokenizer.from_pretrained(weights,local_files_only=True)
    roots = puzzles()
    result = dict(roots=roots,limit=LIMIT,meta={k:meta[k] for k in
                  ("revision","device","torch","cuda","transformers","dtype")})
    proposal,judge = {},{}
    frontier = set(roots)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for n in range(max(map(len,roots)),2,-1):
            layer = {s for s in frontier if len(s)==n}
            cur = score(net,tok,layer,"propose")
            proposal.update(cur)
            children = {u for s,row in cur.items() for u,z in propose(s,row["logits"],LIMIT)}
            judge.update(score(net,tok,children,"judge"))
            frontier.update(children)
            print(n,"cards",len(cur),"menus",len(children),"judgements",flush=True)
    result.update(propose=list(proposal.values()),judge=list(judge.values()))
    output.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
