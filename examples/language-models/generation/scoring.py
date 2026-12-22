"""Score prescribed targets. Count each target once, even with overlapping inputs."""
from math import exp, log, log2
import torch
from copying import batch, load, options, HELD, TRAIN, VOCAB


def totals(scores, targets):
    return -scores.log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)


def windows(net, text, width, stride, reset=False, verbose=False):
    assert 1 <= stride <= width
    ids = torch.tensor([[VOCAB.index(c) for c in text]])
    last = ids.size(1) - 1
    previous, end = 0, min(width, last)
    terms, counted = [], []
    while previous < last:
        start = max(0, end - width)
        # Input i predicts target i+1. Keep only previously unscored targets.
        x = ids[:, start:end]
        pos = torch.arange(x.size(1)) + (0 if reset else start)
        h = net.embedding(x) + net.position(pos)
        for layer in net.layers:
            h, _ = layer(h)
        logits = net.head(h * torch.rsqrt(h.square().mean(-1, keepdim=True)+1e-6)*net.norm)
        here = totals(logits[:, previous-start:], ids[:, previous+1:end+1])
        terms += here[0].tolist()
        counted += list(range(previous+1, end+1))
        if verbose:
            print("inputs", list(range(start, end)), "targets", list(range(previous+1,end+1)))
        previous, end = end, min(end + stride, last)
    assert counted == list(range(1, last+1))
    return torch.tensor(terms, dtype=torch.double)


@torch.no_grad()
def main():
    args = options(question=True)
    net = load(args.snapshot)
    x, gold = batch(HELD)
    z, _ = net(x)
    errors = totals(z[:, 2:], gold)
    print("held-out losses", errors.tolist())
    print("answer PPL", exp(errors[:, 0].mean()), "with EOS", exp(errors.mean()))
    # Score the selected continuation against the same full reference as its group.
    if args.prompt in HELD:
        row = HELD.index(args.prompt)
    else:
        x, _ = batch(TRAIN)
        z, _ = net(x)
        row = TRAIN.index(args.prompt)
    prompt = x[row:row+1, :3]
    first = z[row, 2].softmax(0)
    for a in (3, 4):
        nxt = torch.cat([prompt, torch.tensor([[a]])], dim=1)
        p = net(nxt)[0][0, -1].softmax(-1)[2].item()
        print(args.prompt, "→", VOCAB[a], "then EOS", p, "joint", p*first[a].item())
    for name, small, large in [("A", .5, 2), ("B", 2, 1)]:
        print(name, "token", (small+3*large)/4, "sequence", (small+large)/2)
    bits = -log2(3/8)
    print("下雨了", bits, "bits", "PPL", [2**(bits/n) for n in [4,3]],
          "BPB", bits/len("下雨了".encode()))
    print("下雨", [-log2(p)/6 for p in [1/4,5/16]])
    text = "始甲乙甲乙乙甲甲止"
    u = torch.tensor([[VOCAB.index(c) for c in text]])
    full = totals(net(u[:, :-1])[0], u[:, 1:])[0]
    torch.testing.assert_close(windows(net, text, 8, 8), full)
    print("full", full.tolist())
    for stride in (1, 2, 4):
        for reset in (False, True):
            w = windows(net, text, 4, stride, reset, verbose=not reset)
            torch.testing.assert_close(w[:4], full[:4])
            print(stride, "reset", reset, "NLL", [round(t, 5) for t in w.tolist()],
                  "mean", w.mean().item(), "PPL", exp(w.mean()))
            assert abs(2**(w.mean().item()/log(2))-exp(w.mean())) < 1e-9
    # Ragged last windows and all short lengths.
    for n in range(2, len(text)+1):
        for width in range(1,n+1):
            for stride in range(1,width+1):
                terms = windows(net, text[:n], width, stride)
                if width >= n-1:
                    torch.testing.assert_close(terms, full[:n-1])


if __name__ == "__main__":
    main()
