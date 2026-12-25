"""One target call for a tree. Compare all paths and reuse a noncontiguous branch."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.mini import build, rms_norm
from checks.numeric import cache_error, error

OLD = [2,5]
# The first node consumes the pending input. Other nodes are speculative.
IDS = [7,29,13,17,5,2]
PARENT = [-1,0,0,1,1,3]


def paths():
    chains=[]
    for i,parent in enumerate(PARENT):
        assert -1<=parent<i
        chains.append((chains[parent] if parent>=0 else [])+[i])
    return chains


def forward(net, past, chains, fault=None):
    n,m=len(chains),len(OLD)
    visible=torch.zeros(n,m+n,dtype=torch.bool)
    visible[:,:m]=True
    for i,chain in enumerate(chains):
        visible[i,[m+x for x in chain]]=True
    if fault=="sibling":
        visible[1,m+2]=True
    pos=[m+len(c)-1 for c in chains]
    if fault=="offset":
        pos=list(range(m,m+n))
    x=net.embedding(torch.tensor(IDS))+net.position(torch.tensor(pos))
    store=[]
    for layer,(old_k,old_v) in zip(net.layers,past,strict=True):
        q,k,v=[z.reshape(n,layer.heads,-1).transpose(0,1)
               for z in layer.qkv(rms_norm(x,layer.norm1)).chunk(3,-1)]
        k=torch.cat((old_k[0],k),dim=1)
        v=torch.cat((old_v[0],v),dim=1)
        store.append((k[None],v[None]))
        logits=q @ k.transpose(1,2) / q.size(-1)**.5
        weights=logits.masked_fill(~visible,-torch.inf).softmax(-1)
        x=x+layer.proj((weights@v).transpose(0,1).reshape(n,-1))
        z=rms_norm(x,layer.norm2)
        x=x+layer.down(F.silu(layer.gate(z))*layer.up(z))
    return net.head(rms_norm(x,net.norm)),store


def gather(store,chain,wrong=False):
    index=list(range(len(OLD)))+[len(OLD)+i for i in chain]
    if wrong:
        index=list(range(len(index)))
    return [tuple(t[:,:,index].clone() for t in layer) for layer in store]


@torch.inference_mode()
def main():
    net=build()
    chains=paths()
    _,past=net(torch.tensor([OLD]))
    ref=[]
    for c in chains:
        full=OLD+[IDS[j] for j in c]
        z,history=net(torch.tensor([full]))
        ref.append((z[0,-1],history))
    gold=torch.stack([r[0] for r in ref])
    for fault in ("sibling","offset",None):
        z,store=forward(net,past,chains,fault)
        assert torch.isfinite(z).all()
        gaps=(z-gold).abs().amax(-1)
        print("fault",fault,"max per row",[round(float(d),8) for d in gaps])
        if fault:
            assert gaps.max()>1e-6
            continue
        error(z,gold,"all nodes")
        for c,(_,history) in zip(chains,ref,strict=True):
            cache_error(gather(store,c),history)
    row=0
    output=[]
    while True:
        x=int(z[row].argmax())
        output.append(x)
        child=[j for j,p in enumerate(PARENT) if p==row and IDS[j]==x]
        if not child:
            break
        row,=child
    assert output==[29,17,2,13] and chains[row]==[0,1,3,5]
    print("visible",chains,"argmax",z.argmax(-1).tolist())
    print("committed",output,"selected rows",chains[row])
    y,_=net(torch.tensor([OLD+[IDS[0]]+output]))
    for wrong in (False,True):
        step,_=net(torch.tensor([[x]]),gather(store,chains[row],wrong))
        print("prefix slice" if wrong else "gather","successor max",
              round(float((step[0,-1]-y[0,-1]).abs().max()),9))
        if wrong:
            assert (step[0,-1]-y[0,-1]).abs().max()>1e-6
        else:
            error(step[0,-1],y[0,-1],"next input")


if __name__=="__main__":
    main()
