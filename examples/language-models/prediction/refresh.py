"""Train a tiny mask predictor, then test reuse of stale prompt keys and values."""
import itertools
import math

import torch
from torch import nn
import torch.nn.functional as F

from mtp import REPORTS, VOCAB, entropy, ids, rms

MASK = len(VOCAB)


class Predictor(nn.Module):
    def __init__(self, d=24):
        super().__init__()
        self.emb = nn.Embedding(MASK+1,d)
        self.pos = nn.Parameter(torch.randn(5,d)*.4)
        self.layers = nn.ModuleList([nn.Linear(d,3*d,bias=False) for _ in range(2)])
        self.out = nn.Linear(d,MASK)

    def forward(self,x,causal=False,stale=None):
        h = self.emb(x)+self.pos
        cache = []
        for i,layer in enumerate(self.layers):
            q,k,v = layer(rms(h)).chunk(3,-1)
            if stale is not None:
                k = torch.cat([stale[i][0][:,:1],k[:,1:]],1)
                v = torch.cat([stale[i][1][:,:1],v[:,1:]],1)
            cache.append((k,v))
            a = q @ k.transpose(-1,-2)/math.sqrt(h.size(-1))
            if causal:
                a = a.masked_fill(torch.ones_like(a).triu(1).bool(),-torch.inf)
            h = h + a.softmax(-1) @ v
        return self.out(rms(h)),cache


@torch.no_grad()
def score_orders(model, objective):
    # Four slots, including repeated end markers. Never reveal a target before scoring it.
    answers = [s + "止" * (4 - len(s)) for s in REPORTS]
    truth = torch.stack([ids("始" + s) for s in answers])
    orders = list(itertools.permutations(range(1, 5)))
    factors = []
    for order in orders:
        x = truth.clone()
        x[:, 1:] = MASK
        steps = []
        for i in order:
            assert (x[:, i] == MASK).all()
            logits, _ = model(x)
            steps.append(logits[:, i].log_softmax(-1).gather(1, truth[:, i:i+1]))
            x[:, i] = truth[:, i]
        factors.append(torch.cat(steps, dim=1))
    logs = torch.stack(factors, dim=1)  # report, order, step
    joint = logs.sum(-1)
    mixture = joint.logsumexp(1) - math.log(len(orders))
    print("per slot: empirical %.8f mixture %.8f mean NLL %.8f" %
          (entropy(answers)/4, -mixture.mean()/4, -joint.mean()/4))
    assert (mixture >= joint.mean(1) - 1e-12).all()
    assert abs(objective + joint.mean()/4) < 1e-12
    for j in [joint[0].argmin().item(), joint[0].argmax().item()]:
        print(answers[0], orders[j], "factors",
              [round(x.item(), 6) for x in logs[0, j].exp()],
              "joint %.8f" % joint[0, j].exp())


def fit():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    torch.set_default_dtype(torch.float64)
    model = Predictor()
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    rows,labels,weights = [],[],[]
    for report in REPORTS:
        y = ids("始"+report+"止"*(4-len(report)))
        for m in range(1,5):
            for hidden in itertools.combinations(range(1,5),m):
                x = y.clone()
                x[list(hidden)] = MASK
                rows.append(x)
                labels.append(y)
                weights.append(1/(len(REPORTS)*4*math.comb(4,m)*m))
    rows, labels = torch.stack(rows), torch.stack(labels)
    w = torch.tensor(weights)[:,None]*(rows==MASK)
    assert abs(w.sum()-1)<1e-12
    for step in range(160):
        opt.zero_grad()
        logits,_ = model(rows)
        loss = (F.cross_entropy(logits.transpose(1,2),labels,reduction='none')*w).sum()
        loss.backward()
        opt.step()
        if step in (0,159):
            print("step",step,"before update %.6f" % loss.detach())
    with torch.no_grad():
        logits,_ = model(rows)
        final = (F.cross_entropy(logits.transpose(1,2),labels,reduction='none')*w).sum()
        print("after 160 updates, exact masked objective per position %.8f" % final)
    score_orders(model, final)
    return model


def decode(model,size):
    x = torch.tensor([[0]+[MASK]*4])
    for start in range(1,5,size):
        for _ in range(size):
            p = model(x)[0][0].softmax(-1)
            conf, guess = p.max(-1)
            i = max((j for j in range(start,start+size) if x[0,j]==MASK),key=lambda j:conf[j])
            x[0,i] = guess[i]
            print("block",size,"pick",i,"%.4f" % conf[i],"".join((VOCAB+"□")[j] for j in x[0]))
    return x


def reuse(model):
    before = torch.tensor([[0,1,MASK,MASK,4]])
    after = torch.tensor([[0,1,MASK,3,4]])
    for causal in (True,False):
        prev,old = model(before,causal)
        new,fresh = model(after,causal)
        bad,_ = model(after,causal,old)
        for i,(a,b) in enumerate(zip(old,fresh)):
            print("causal",causal,"layer",i+1,"prompt K/V changes",
                  *(round((u[0,0]-v[0,0]).norm().item(),7) for u,v in zip(a,b)))
        p,q,r = [s[0,2].softmax(-1) for s in (prev,new,bad)]
        delta = (q-r).abs().sum().item()/2
        print("at slot 2, P(雨) before/fresh/stale %.6f %.6f %.6f, TV fresh/stale %.8f" %
              (p[2],q[2],r[2],delta))
        if causal:
            assert torch.equal(p,q) and torch.equal(q,r)
        else:
            assert delta>1e-6


if __name__ == "__main__":
    net = fit()
    with torch.no_grad():
        decode(net,4)
        decode(net,2)
        reuse(net)
