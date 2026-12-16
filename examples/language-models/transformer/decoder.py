"""Two-layer causal LM for looking up one of three records. CPU, no downloads."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

KEYS, COLORS = "甲乙丙", "红蓝绿"
VOCAB = ([k+c for k in KEYS for c in COLORS] + ["·"] +
         ["问"+k for k in KEYS] + list(COLORS) + ["止"])
D, HEADS, FF = 12, 3, 32
EPS = 1e-6


def ids(words):
    return [VOCAB.index(w) for w in words]


def data():
    for values in itertools.product(COLORS, repeat=3):
        book = dict(zip(KEYS, values))
        for order in itertools.permutations(KEYS):
            for key in KEYS:
                prompt = [k + book[k] for k in order] + ["·"] * 4 + ["问" + key]
                yield ids(prompt + [book[key], "止"])


def rope(x, positions):
    """(..., time, head_dim), consecutive pairs of coordinates."""
    d = x.shape[-1]
    freq = 10000.0 ** (-torch.arange(0, d, 2, dtype=x.dtype) / d)
    angle = positions[:, None] * freq
    a, b = x[..., ::2], x[..., 1::2]
    c, s = angle.cos(), angle.sin()
    return torch.stack((a*c - b*s, a*s + b*c), dim=-1).flatten(-2)


def rms(x, gain):
    return gain * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def matrix(n, m):
    return nn.Linear(n, m, bias=False)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.Parameter(torch.ones(D))
        self.n2 = nn.Parameter(torch.ones(D))
        self.q, self.k, self.v, self.o = (matrix(D, D) for _ in range(4))
        self.gate, self.up, self.down = matrix(D, FF), matrix(D, FF), matrix(FF, D)

    def forward(self, x, positions, mask, *, sdpa=False, log=None):
        b, t, d = x.shape
        u = rms(x, self.n1)

        def project(layer):
            return layer(u).reshape(b, t, HEADS, d//HEADS).transpose(1, 2)

        q, k = (rope(project(proj), positions) for proj in (self.q, self.k))
        v = project(self.v)
        if sdpa:
            heads = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            z = (q @ k.transpose(-2, -1)) / (d//HEADS)**0.5
            w = z.masked_fill(~mask, -torch.inf).softmax(-1)
            heads = w @ v
        a = self.o(heads.transpose(1, 2).reshape(b, t, d))
        r = x + a
        y = rms(r, self.n2)
        f = self.down(F.silu(self.gate(y)) * self.up(y))
        if log is not None:
            log.append(dict(x=x, norm=u, q=q, k=k, v=v, a=a, r=r, f=f, out=r+f))
            if not sdpa:
                log[-1]["weights"] = w
        return r + f


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), D)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.gain = nn.Parameter(torch.ones(D))
        self.head = matrix(D, len(VOCAB))

    def forward(self, tokens, *, start=0, sdpa=False, log=None, cut="none"):
        t = tokens.shape[1]
        x = self.embedding(tokens)
        positions = torch.arange(t) + start
        visible = torch.ones(t, t, dtype=torch.bool).tril()
        for i, block in enumerate(self.blocks):
            mask = visible.clone()
            # Try to exclude the first record from prediction at position 7.
            if cut == "direct":
                mask[7, 0] = False
            elif cut == "all":
                mask[1:, 0] = False
            elif cut != "none":
                raise ValueError(cut)
            x = block(x, positions, mask, sdpa=sdpa, log=log)
        return self.head(rms(x, self.gain))


def fit(steps=120):
    torch.set_num_threads(1)
    torch.manual_seed(23)
    model = Decoder().double()
    tokens = torch.tensor(list(data()))
    assert tokens.shape == (486, 10)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for step in range(steps+1):
        logits = model(tokens[:, :-1])[:, 7:9, :]
        target = tokens[:, 8:10]
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        if step in (0, 20, 60, steps):
            count = (logits.argmax(-1) == target).sum(0)
            print(step, "loss", round(loss.item(), 8), "answers, stops", count.tolist())
        if step == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), tokens


def numbers(x):
    return [round(i, 6) for i in x.tolist()]


@torch.no_grad()
def inspect(model, tokens):
    print(torch.__version__, "CPU float64")
    print("parameters", sum(p.numel() for p in model.parameters()))
    print("names", list(enumerate(VOCAB)))
    for name, value in model.named_parameters():
        print(name, list(value.shape))
    x = torch.tensor([ids(["甲红", "乙蓝", "丙绿"] + ["·"]*4 + ["问甲"])])
    both = torch.cat((x, x.clone()))
    both[1, 0] = ids(["甲蓝"])[0]
    log = []
    z = model(both, log=log)
    print("prompts", both.tolist())
    for i, layer in enumerate(log):
        print("layer", i+1)
        for name in ["x", "a", "r", "f", "out"]:
            print(name, numbers(layer[name][0, -1]))
        print("head weights", [numbers(row) for row in layer["weights"][0, :, -1]])
    print("last normalized", numbers(rms(log[-1]["out"], model.gain)[0, -1]))
    print("logits", numbers(z[0, -1]))
    print("p", numbers(z[0, -1].softmax(0)))
    for cut in ["none", "direct", "all"]:
        log = []
        scores = model(both, cut=cut, log=log)
        effects = [(layer["out"][0] - layer["out"][1]).abs().amax(-1) for layer in log]
        diff = (scores[0, -1] - scores[1, -1]).abs().max().item()
        print(cut, "layer max deltas", *map(numbers, effects))
        print("last logits delta", round(diff, 8),
              "p(red)", numbers(scores[:, -1].softmax(-1)[:, 13]))
        if cut == "direct":
            assert effects[0][-1] == 0 and diff > 1e-5
        if cut == "all":
            assert diff == 0
    for u in (0.41, 0.61):
        logits = model(x)
        p = logits[0, -1].softmax(-1)
        cdf = p.cumsum(0)
        cdf[-1] = 1.
        token = int(torch.searchsorted(cdf, u, right=True))
        print("input", x.tolist(), "uniform", u, "interval",
              round(cdf[token].item() - p[token].item(), 8), round(cdf[token].item(), 8),
              "chosen", VOCAB[token])
        if VOCAB[token] == "止":
            break
        x = torch.cat((x, torch.tensor([[token]])), dim=1)
    cases = tokens[:, :-1]
    reference = model(cases)
    for name, candidate in (("sdpa", model(cases, sdpa=True)),
                            ("shift +19", model(cases, start=19)),
                            ("without last token", model(cases[:, :-1]))):
        expected = reference[:, :candidate.size(1)]
        torch.testing.assert_close(candidate, expected, atol=1e-10, rtol=1e-10)
        print(name, "max error", (candidate-expected).abs().max().item())


@torch.no_grad()
def export_trace(model, path):
    rows = [ids([first, "乙蓝", "丙绿"] + ["·"]*4 + ["问甲"]) for first in ("甲红", "甲蓝")]
    result = {"vocab": VOCAB, "words": [[VOCAB[i] for i in row] for row in rows]}
    for cut in ("none", "direct", "all"):
        log = []
        z = model(torch.tensor(rows), cut=cut, log=log)
        result[cut] = dict(states=torch.stack([log[0]["x"], log[0]["out"], log[1]["out"]]).tolist(),
                           p=z[:, -1].softmax(-1).tolist(), logits=z[:, -1].tolist())
        if cut == "none":
            y = rms(log[1]["out"][0, -1], model.gain)
            terms = y*model.head.weight[13]
            assert abs(terms.sum()-z[0,-1,13]) < 1e-10
            print("last coordinate 0 before norm", log[1]["out"][0,-1,0].item())
            print("rms denominator", (log[1]["out"][0,-1].square().mean()+EPS).sqrt().item(),
                  "gain", model.gain[0].item())
            print("red weights", numbers(model.head.weight[13]))
            print("red contributions", numbers(terms))
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, help="save a portable state dictionary")
    ap.add_argument("--trace", type=Path, help="save the states for the path diagram")
    args = ap.parse_args()
    model, tokens = fit()
    inspect(model, tokens)
    if args.trace:
        export_trace(model, args.trace)
    if args.export:
        args.export.write_text(json.dumps({n: v.tolist() for n, v in model.state_dict().items()},
                                          ensure_ascii=False) + "\n")
