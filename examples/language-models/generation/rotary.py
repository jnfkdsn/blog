"""Append to the chapter 9 decoder. Compare with whole-sequence computation."""
import json
from runpy import run_path
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent / "transformer"
base = run_path(str(ROOT / "decoder.py"))
rms, rope, heads = base["rms"], base["rope"], base["HEADS"]


def append(net, tokens, past, start, trace=None):
    b,s = tokens.shape
    p = past[0][0].size(-2)
    positions = torch.arange(s) + start
    mask = torch.arange(p+s)[None,:] <= (p+torch.arange(s))[:,None]
    x = net.embedding(tokens)
    saved = []
    for block, (pk,pv) in zip(net.blocks, past, strict=True):
        u = rms(x,block.n1)
        q,k,v = [w(u).reshape(b,s,heads,-1).transpose(1,2) for w in (block.q,block.k,block.v)]
        raw = (q, k)
        q = rope(q, positions)
        k = torch.cat((pk,rope(k,positions)),2)
        v = torch.cat((pv,v),2)
        saved.append((k,v))
        a = F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        if trace is not None:
            scores = (q @ k.transpose(-1, -2)) / q.shape[-1]**0.5
            weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
            torch.testing.assert_close(weights @ v, a)
            trace.append((raw, scores[..., p:][..., mask[:, p:]],
                          weights[..., p:][..., mask[:, p:]], scores[..., :p]))
        x = x + block.o(a.transpose(1,2).reshape(b,s,-1))
        y = rms(x,block.n2)
        x = x + block.down(F.silu(block.gate(y))*block.up(y))
    return net.head(rms(x,net.gain)), saved


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    model = base["Decoder"]().double().eval()
    state = json.loads((ROOT/"results/state.json").read_text())
    model.load_state_dict({k:torch.tensor(v,dtype=torch.double) for k,v in state.items()})
    ids = torch.tensor(list(base["data"]()))[:,:-1]
    logs = []
    full = model(ids,log=logs)
    for p in (7,8):
        earlier = []
        model(ids[:,:p],log=earlier)
        past = [(r["k"],r["v"]) for r in earlier]
        for offset in (p,0):
            z,kv = append(model,ids[:,p:],past,offset)
            err = (z-full[:,p:]).abs().amax((0,2)).tolist()
            print(len(ids),"past",p,"start",offset,"max logit errors",err,
                  "same argmax per row",(z.argmax(-1)==full[:,p:].argmax(-1)).sum(0).tolist())
            if offset==p:
                torch.testing.assert_close(z,full[:,p:],atol=1e-10,rtol=1e-10)
                for pair,row in zip(kv,logs):
                    for actual,n in zip(pair,("k","v")):
                        torch.testing.assert_close(actual,row[n],atol=1e-10,rtol=1e-10)
            else:
                assert max(err)>1e-3
                if p == 7:
                    prompt=base["ids"](["乙蓝","丙红","甲绿"]+["·"]*4+["问甲"])
                    i=int((ids[:,:8]==torch.tensor(prompt)).all(-1).nonzero().item())
                    green=base["VOCAB"].index("绿")
                    assert int(z[i,0].argmax())==int(full[i,7].argmax())==green
                    print("row", i, "prompt", prompt,"p(green) full vs reset",
                          full[i,7].softmax(0)[green].item(),z[i,0].softmax(0)[green].item())


if __name__ == "__main__":
    main()
