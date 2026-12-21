"""One shared vocabulary, a causal backbone, a parallel head and a serial head."""
from collections import Counter
import math

import torch
from torch import nn
import torch.nn.functional as F

VOCAB = "始下雨了止雪大天"
REPORTS = ["下雨了"]*3 + ["下雨"] + ["下雪了"]*2 + ["大雨天"]*2


def entropy(words):
    return -sum((n/len(words))*math.log(n/len(words)) for n in Counter(words).values())


def ids(s):
    return torch.tensor([VOCAB.index(t) for t in s])


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, d*2), nn.SiLU(), nn.Linear(d*2, d))

    def forward(self, x, causal=True):
        q,k,v = self.qkv(rms(x)).chunk(3,dim=-1)
        scores = q @ k.T / math.sqrt(x.shape[-1])
        if causal:
            scores = scores.masked_fill(torch.ones_like(scores).triu(1).bool(), -torch.inf)
        x = x + scores.softmax(-1) @ v
        return x + self.ff(rms(x))


class Model(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Parameter(torch.randn(5, d)*.2)
        self.base, self.parallel, self.serial = [Block(d) for _ in range(3)]
        self.proj = nn.Linear(2*d, d, bias=False)
        self.head = nn.Linear(d, len(VOCAB), bias=False)

    def trunk(self, x):
        return self.base(self.emb(x)+self.pos[:len(x)])

    def join(self, h, next_ids, causal=True):
        x = self.proj(torch.cat((rms(h),rms(self.emb(next_ids))),dim=-1))
        return self.head(rms(self.serial(x,causal)))

    def forward(self, x, detach=False, causal=True):
        # x includes both the initial and the terminal symbol.
        h = self.trunk(x[:-1])
        main = self.head(rms(h))
        par = self.head(rms(self.parallel(h[:-1])))
        prev = h[:-1].detach() if detach else h[:-1]
        ser = self.join(prev,x[1:-1],causal)
        return main, par, ser


@torch.no_grad()
def rollback(model):
    # A controlled substitution, not a sample from the rejection distribution.
    h = model.trunk(ids("始下雨"))
    rejected, corrected = ids("下雨了"), ids("下雨天")
    left, right = model.join(h, rejected), model.join(h, corrected)
    delta = (left - right).abs().amax(-1)
    print("aux 了 -> 天, max logit changes", [round(v.item(), 7) for v in delta])
    assert not delta[:-1].any() and delta[-1] > 1e-4

    # Recompute the last auxiliary row, reading either the confirmed prefix or stale K,V.
    def kv(t):
        x = model.proj(torch.cat((rms(h), rms(model.emb(t))), dim=-1))
        return x, model.serial.qkv(rms(x)).chunk(3, dim=-1)
    _, (_, old_k, old_v) = kv(rejected)
    x, (q, k, v) = kv(corrected)
    def last(keys, values):
        attn = (q[-1] @ keys.T / math.sqrt(x.size(-1))).softmax(-1)
        y = x[-1] + attn @ values
        return model.head(rms(y + model.serial.ff(rms(y))))
    def repair(old, new):
        return torch.cat([old[:-1], new[-1:]])
    fixed = last(repair(old_k, k), repair(old_v, v))
    stale = last(old_k, old_v)
    torch.testing.assert_close(fixed, right[-1], atol=1e-12, rtol=0)
    gap = (stale - right[-1]).abs().max()
    print("correct query, stale final auxiliary K/V: max logit error %.7f" % gap)
    assert gap > 1e-5


def test():
    torch.manual_seed(36)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    pairs = [(w[1], (w+"止")[2]) for w in REPORTS if w.startswith("下")]
    u,v = list(zip(*pairs))
    print("given 下:", Counter(pairs))
    print("H(B) %.6f H(C) %.6f H(C|B) %.6f I %.6f" %
          (entropy(u),entropy(v),entropy(pairs)-entropy(u),entropy(u)+entropy(v)-entropy(pairs)))

    model = Model(16)
    rollback(model)
    x = ids("始下雨了止")
    logits = model(x)
    for k, word in [(2,"雪"),(3,"天")]:
        alt = x.clone()
        alt[k] = VOCAB.index(word)
        diffs = [(a-b).abs().amax(-1) for a,b in zip(logits,model(alt))]
        print("replace", k, "first changed logit rows",
              [next(iter(torch.where(d>1e-10)[0].tolist()),None) for d in diffs])
        assert all((d[:k-shift] < 1e-10).all() for d,shift in zip(diffs,(0,0,1)))
    leak = (model(x,causal=False)[2]-model(alt,causal=False)[2])[1].abs().max()
    print("bidirectional auxiliary leak at row 1 %.6f" % leak)
    assert leak > 1e-4
    for stop in (False, True):
        out = model(x,detach=stop)
        ce = F.cross_entropy(out[2], x[2:], reduction="sum")
        aux = ce / (len(x)-1)
        print("detach",stop,"sum %.6f /T %.6f /valid %.6f" %
              (ce,aux,ce/(len(x)-2)))
        params = [model.base.qkv.weight, model.emb.weight, model.head.weight, model.proj.weight]
        g = torch.autograd.grad(aux, params, allow_unused=True)
        print("aux-only grad lengths", ["none" if p is None else round(p.norm().item(),6) for p in g])
        assert (g[0] is None)==stop and g[1].norm()>0 and g[2].norm()>0

    # Train on all eight reports. Do not include the parallel branch in the loss.
    opt = torch.optim.AdamW(model.parameters(),lr=.012)
    samples = [ids("始"+s+"止") for s in REPORTS]
    for step in range(100):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for s in samples:
            main,_,ser = model(s)
            total = total + F.cross_entropy(main,s[1:],reduction="sum")
            total = total + .3*F.cross_entropy(ser,s[2:],reduction="sum")
        loss = total / sum(len(s)-1 for s in samples)
        loss.backward()
        opt.step()
        if step in (0,99):
            print("step",step,"weighted loss before update %.6f" % loss.detach())

    with torch.no_grad():
        rollback(model)
        def output(h):
            return model.head(rms(h[-1])).softmax(-1)
        prefix = ids("始下")
        h = model.trunk(prefix)
        p = output(h)
        print("main rain/snow", ["%.5f" % p[VOCAB.index(c)] for c in "雨雪"])
        for b in "雨雪":
            longer = ids("始下"+b)
            q = model.join(h,longer[1:])[-1].softmax(-1)
            target = output(model.trunk(longer))
            overlap = torch.minimum(q,target).sum()
            print(b, "draft/target P(了) %.6f %.6f overlap %.6f" %
                  (q[3],target[3],overlap))
            point = torch.zeros_like(q)
            point[q.argmax()] = 1.
            for proposal in (q, point):
                accepted = torch.minimum(target,proposal)
                remainder = (target-proposal).clamp_min(0)
                recovered = accepted
                if remainder.sum()>0:
                    recovered = accepted + (1-accepted.sum()) * remainder/remainder.sum()
                assert torch.allclose(recovered,target,atol=1e-12,rtol=0)
            print("fixed draft", VOCAB[int(q.argmax())], "random target acceptance %.6f" % accepted.sum())
            assert torch.allclose(q,model(x if b=="雨" else ids("始下雪了止"))[2][1].softmax(-1))
            assert abs(overlap-(1-(q-target).abs().sum()/2))<1e-10


if __name__ == "__main__":
    test()
