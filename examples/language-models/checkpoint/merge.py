"""Convert the chapter 9 MHA checkpoint to MQA and continue on its 486 training prompts."""
import json
from copy import deepcopy
from pathlib import Path
from runpy import run_path

import torch
from torch import nn
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]/'transformer'
source = run_path(str(root/'decoder.py'))
rope, rms = source['rope'], source['rms']


def pool(old, method):
    heads = old.weight.detach().view(3, 4, 12)
    w = heads.mean(0) if method == 'mean' else heads[0]
    layer = nn.Linear(12, 4, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(w)
    return layer


class SharedBlock(nn.Module):
    def __init__(self, original, method):
        super().__init__()
        self.layer = deepcopy(original)
        self.layer.k = pool(original.k, method)
        self.layer.v = pool(original.v, method)

    def forward(self, x, pos, mask, **kwargs):
        a = self.layer
        u = rms(x, a.n1)
        q = a.q(u).unflatten(-1, (3,4)).transpose(1,2)
        k = a.k(u)[:, None]
        v = a.v(u)[:, None]
        score = rope(q, pos) @ rope(k, pos).transpose(-1, -2) / 2
        w = score.masked_fill(~mask, -torch.inf).softmax(-1)
        x = x + a.o((w @ v).transpose(1,2).reshape_as(x))
        u = rms(x, a.n2)
        return x + a.down(F.silu(a.gate(u)) * a.up(u))


def convert(model, method):
    m = deepcopy(model)
    m.blocks = nn.ModuleList(SharedBlock(b, method) for b in model.blocks)
    return m


@torch.no_grad()
def change_basis(m, ids):
    # PyTorch stores [out_features, in_features]. Flip the output rows of V_1
    # and the matching input columns of O in the first block, and nothing else.
    flipped = deepcopy(m)
    first = flipped.blocks[0]
    first.v.weight[4:8, :].neg_()
    first.o.weight[:, 4:8].neg_()
    x = ids[:, :-1]
    a, b = m(x), flipped(x)
    torch.testing.assert_close(a, b, atol=1e-12, rtol=0)
    print('MHA all logits', list(a.shape), 'max error', (a-b).abs().max().item())
    left, right = convert(m, 'mean'), convert(flipped, 'mean')
    a, b = left(x), right(x)
    assert not torch.allclose(a, b)
    print('after means, max logit error', (a-b).abs().max().item())
    # Evaluate actual greedy generation, including the next call for EOS.
    def solved(net, z):
        color = z[:,7].argmax(-1)
        actual = torch.cat((ids[:, :8], color[:,None]), dim=1)
        stop = net(actual)[:, -1].argmax(-1)
        return (color == ids[:,8]) & (stop == ids[:,9])
    old, new = solved(left,a), solved(right,b)
    print('both solved, old only, new only, neither',
          int((old & new).sum()), int((old & ~new).sum()),
          int((~old & new).sum()), int((~old & ~new).sum()))
    return flipped, right


def measure(m, ids, label, steps):
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    print(label, 'parameters', sum(p.numel() for p in m.parameters()))
    for step in range(steps+1):
        logits = m(ids[:, :-1])[:, 7:9]
        target = ids[:, 8:]
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        if step in (0, 1, 5, 20, 60):
            with torch.no_grad():
                first = logits[:, 0].argmax(-1)
                right = first == target[:, 0]
                actual = torch.cat((ids[:, :8], first[:, None]), dim=1)
                stop = m(actual)[:, -1].argmax(-1) == target[:, 1]
                print(step, 'mean NLL', round(loss.item(), 7), 'color', int(right.sum()),
                      'color + EOS', int((right & stop).sum()))
        if step < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(23)
    m = source['Decoder']().double()
    state = json.loads((root/'results/state.json').read_text())
    m.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k,v in state.items()})
    ids = torch.tensor(list(source['data']()))
    measure(m, ids, 'original', 0)
    measure(convert(m, 'first'), ids, 'first', 0)
    measure(convert(m, 'mean'), ids, 'mean', 60)
    flipped, merged = change_basis(m, ids)
    measure(flipped, ids, 'flipped', 0)
    measure(merged, ids, 'flipped then mean', 0)


if __name__ == '__main__':
    main()
