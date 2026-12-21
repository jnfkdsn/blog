"""Two decoder layers, one binary question per example. CPU, no positional features."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH, WINDOW, LENGTH, BATCH = 16, 4, 16, 32
STEPS = 160


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.before, self.after = nn.LayerNorm(16), nn.LayerNorm(16)
        self.qkv = nn.Linear(16, 48, bias=False)
        self.out = nn.Linear(16, 16, bias=False)
        self.ff = nn.Sequential(nn.Linear(16, 32, bias=False), nn.GELU(),
                                nn.Linear(32, 16, bias=False))

    def forward(self, x, visible):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.before(x)).view(b, t, 3, 2, 8).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / (8 ** .5)
        weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
        x = x + self.out((weights @ v).transpose(1, 2).reshape(b, t, 16))
        return x + self.ff(self.after(x))


class Answer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(11, 16)
        self.first, self.last = Block(), Block()
        self.output = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 2, bias=False))

    def forward(self, tokens, wide):
        pos = torch.arange(tokens.size(1))
        age = pos[:, None] - pos
        local = (age >= 0) & (age < WINDOW)
        x = self.first(self.embed(tokens), local)
        x = self.last(x, age >= 0 if wide else local)
        return self.output(x[:, -1])


def training(seed):
    rng = torch.Generator().manual_seed(5000 + seed)
    for _ in range(STEPS):
        x = torch.randint(4, 10, (BATCH, LENGTH), generator=rng)
        distance = torch.randint(2, 15, (BATCH,), generator=rng)
        a, b = torch.randint(2, (2, BATCH), generator=rng)
        x[torch.arange(BATCH), LENGTH-1-distance] = a
        x[:, -2], x[:, -1] = b + 2, 10
        yield x, a


def pairs(t, d, groups=64):
    """Per background, compare (A0,B0), (A1,B0), (A0,B1), (A1,B1)."""
    assert 2 <= d < t
    g = torch.Generator().manual_seed(900000 + 1000*t + d)
    x = torch.randint(4, 10, (groups, t), generator=g).repeat_interleave(4, 0)
    a = torch.tensor([0, 1, 0, 1]).repeat(groups)
    b = torch.tensor([0, 0, 1, 1]).repeat(groups)
    x[:, -1-d], x[:, -2], x[:, -1] = a, b+2, 10
    return x, a


@torch.no_grad()
def measure(model, wide, t, d):
    x, y = pairs(t, d)
    scores = torch.cat([model(part, wide) for part in x.split(32)])
    if not wide and d > 6:
        assert torch.equal(scores[::2], scores[1::2])
    correct = (scores.argmax(-1) == y).float()
    agree = (x[:, -2] - 2 == y)
    return (correct.mean().item(), correct[agree].mean().item(),
            correct[~agree].mean().item(), F.cross_entropy(scores, y).item())


def train(seed, wide, copy_hint=False):
    torch.manual_seed(seed)
    m = Answer()
    opt = torch.optim.AdamW(m.parameters(), lr=.003, weight_decay=.01, foreach=False)
    for step, (x, y) in enumerate(training(seed), 1):
        if copy_hint:
            x[:, -2] = y + 2
        loss = F.cross_entropy(m(x, wide), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        yield step, m


def cost(wide, dense=False):
    t = LENGTH
    pairs_local = sum(min(i, WINDOW) for i in range(1, t+1))
    pairs_total = pairs_local + (t*(t+1)//2 if wide else pairs_local)
    if dense:
        pairs_total = 2*t*t
    # Per sequence. Count training matrix FLOPs only, including a single readout.
    return 6*(t*2*2048 + 32 + 2*WIDTH*pairs_total)


if __name__ == '__main__':
    torch.set_num_threads(1)
    print('parameters', sum(p.numel() for p in Answer().parameters()))
    print('matrix FLOPs per sequence', cost(False), cost(True), cost(True, dense=True))
    print('T d local accuracy / global accuracy')
    for _, a in train(0, False):
        pass
    for _, b in train(0, True):
        pass
    for t, d in [(8, 2), (16, 6), (16, 7), (64, 60)]:
        print(t, d, measure(a, False, t, d)[0], measure(b, True, t, d)[0])
