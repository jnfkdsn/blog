"""A controlled information ablation, not a reproduction of a trained draft model.
Freeze the reader decoder. Fit a ridge regression to predict a hidden state,
and compare proposals at EXACTLY the same prefixes (target path weights).
"""
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.mini import build, rms_norm

net=build()
vocab=net.embedding.num_embeddings


def read(ids):
    # Last block output, before the final RMSNorm.
    x=net.embedding(ids) + net.position(torch.arange(ids.shape[1]))
    for layer in net.layers:
        x,_=layer(x)
    return x[:,-1]


def distribution(h):
    return net.head(rms_norm(h,net.norm)).softmax(-1)


def inputs(h,token,depth,mode):
    direct=net.embedding(token)+net.position(torch.full_like(token,depth))
    if mode=="state":
        return h
    if mode=="token":
        return direct
    return torch.cat((h,direct),dim=-1)


def expand(ids):
    return torch.cat([ids.repeat_interleave(vocab,0),
                      torch.arange(vocab).repeat(len(ids))[:,None]],dim=1)


def fit(seeds,mode):
    rows=[]
    target=[]
    for ids in seeds:
        branches=expand(ids)
        h=read(ids).repeat_interleave(vocab,0)
        rows.append(inputs(h,branches[:,-1],ids.shape[1],mode))
        target.append(read(branches))
    x=torch.cat(rows)
    y=torch.cat(target)
    return torch.linalg.solve(x.T@x+1e-3*torch.eye(x.shape[1],dtype=x.dtype),x.T@y)


def tv(p,q):
    return (p-q).abs().sum(-1)/2


@torch.inference_mode()
def main():
    prompt=torch.tensor([[2,5,7]])
    one=expand(prompt)
    two=expand(one)
    # Training has uniformly sampled prefixes, none beginning with the test prompt.
    seeds=[]
    for n in (3,4):
        ids=torch.randint(0,vocab,(256,n))
        seeds.append(ids[(ids[:,:3]!=prompt).any(-1)])
    h,h1,h2=map(read,(prompt,one,two))
    w=distribution(h)[0]
    p1,p2=distribution(h1),distribution(h2)
    joint=(w[:,None]*p1).flatten()
    assert abs(float(joint.sum())-1)<1e-12
    for ids,p in [(one,p1),(two,p2)]:
        expected=net(ids)[0][:,-1].softmax(-1)
        assert (p-expected).abs().max()<1e-12
    # Optimal marginal for expected log loss, computed by summing all target paths.
    marginal=w@p1
    print("P(v|s) exact marginal weighted TV",round(float(w@tv(p1,marginal)),6))
    for mode in ("state","token","both"):
        proj=fit(seeds,mode)
        def predict(h,ids):
            return inputs(h.repeat_interleave(vocab,0),ids[:,-1],ids.shape[1]-1,mode)@proj
        a1=predict(h,one)
        teacher=predict(h1,two)
        rollout=predict(a1,two)
        metrics=[w@tv(p1,distribution(a1)),joint@tv(p2,distribution(teacher)),
                 joint@tv(p2,distribution(rollout))]
        print(mode, "first / next with target features / next with estimated features",
              *(round(float(x),6) for x in metrics))
        if mode=="token":
            assert torch.equal(teacher,rollout)
        if mode=="both":
            for u in [29,13]:
                a=int(distribution(a1[u]).argmax())
                print("u",u,"proposed",a,"target",int(p1[u].argmax()),
                      "overlap",round(float(1-tv(p1[u],distribution(a1[u]))),6))


if __name__=="__main__":
    main()
