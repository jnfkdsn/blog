"""Can a coarse check miss a wrong computation? Reuse the chapter 9 and 11 snapshots."""
from copy import deepcopy
import json
import torch
from torch.nn import functional as F

from copying import options, SNAPSHOT, ALL, VOCAB, load, batch
from cache import append, kv_errors
from gradients import cut, loss
import rotary


def restricted(net, ids, mode):
    if mode == "full":
        return net(ids)[0]
    x = net.embedding(ids) + net.position(torch.arange(ids.size(1)))

    def norm(x, w):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w

    for layer in net.layers:
        if mode == 'self':
            # Only one visible key per query. Its softmax weight is exactly 1.
            value = layer.qkv(norm(x, layer.norm1)).chunk(3, dim=-1)[2]
            x = x + layer.proj(value)
        else:
            assert mode == 'zero'
        u = norm(x, layer.norm2)
        x = x + layer.down(F.silu(layer.gate(u)) * layer.up(u))
    return net.head(norm(x, net.norm))


@torch.no_grad()
def ablate(net):
    x, _ = batch(ALL)
    prompt = x[:, :3]
    for mode in ['full', 'self', 'zero']:
        p = restricted(net, prompt, mode)[:, -1].softmax(-1)
        actual = p.argmax(-1, keepdim=True)
        active = actual[:, 0] != VOCAB.index("止")
        replies = [VOCAB[i] for i in actual[:, 0].tolist()]
        if active.any():
            prefix = torch.cat((prompt[active], actual[active]), 1)
            second = restricted(net, prefix, mode)[:, -1].argmax(-1)
            for row, token in zip(active.nonzero().flatten().tolist(), second.tolist()):
                replies[row] += VOCAB[token]
        print(mode, [(a, reply, round(float(row[i]), 9))
                     for a, reply, i, row in zip(ALL, replies, actual[:, 0], p)])
        if mode != 'full':
            torch.testing.assert_close(p[:2], p[[3, 2]], atol=1e-14, rtol=0)


@torch.no_grad()
def wrong_mask(net):
    x, y = batch(ALL)
    full = net(x)[0][:, 2:]
    prefix = net(x[:, :2])[1]
    for mode in ['offset', 'corner', 'open']:
        z, _ = append(net, x[:, 2:], prefix, mode)
        same = int((z.argmax(-1) == full.argmax(-1)).sum())
        nll = -z[2:].log_softmax(-1).gather(-1, y[2:, :, None]).squeeze(-1)
        # Normalize over all permitted symbols, keeping the teacher's answer as input.
        print(mode, 'same top', same, 'held targets', nll.tolist(),
              'mean', float(nll.mean()), 'exp', float(nll.mean().exp()))
        if mode == 'offset':
            torch.testing.assert_close(z, full)



@torch.no_grad()
def leak_by_layer(net):
    x, _ = batch(ALL)
    prefix = net(x[:, :2])[1]
    suffix = x[:, 2:]
    # Use the same SDPA computation on both sides, including the two-row suffix.
    ref, cache = append(net, suffix, prefix)
    torch.testing.assert_close(ref, net(x)[0][:, 2:])
    for opened in [(), (0,), (1,), (0, 1)]:
        out, kv = append(net, suffix, prefix, open_layers=opened)
        rows = (out-ref).abs().amax((0, 2)).tolist()
        errs = kv_errors(cache, kv)
        print('open layers (one-based)', [i+1 for i in opened],
              'max per new row', rows, 'max KV by layer', errs)
        assert errs[0] == 0
        if 0 not in opened:
            torch.testing.assert_close(kv, cache)
            torch.testing.assert_close(out[:, -1], ref[:, -1])
        if opened == (0, 1):
            torch.testing.assert_close(out, append(net, suffix, prefix, 'open')[0])


@torch.no_grad()
def phases():
    r = rotary
    net = r.base['Decoder']().double().eval()
    state = json.loads((r.ROOT / 'results/state.json').read_text())
    net.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k, v in state.items()})
    x = torch.tensor(list(r.base['data']()))[:, :-1]
    rows = []
    net(x[:, :7], log=rows)
    past = [(d['k'], d['v']) for d in rows]
    good, bad = [], []
    z = r.append(net, x[:, 7:], past, 7, good)[0]
    torch.testing.assert_close(z, net(x)[:, 7:])
    r.append(net, x[:, 7:], past, 0, bad)
    for i, (a, b) in enumerate(zip(good, bad)):
        delta = lambda u, v: (u-v).abs().max().item()
        raw = [delta(u, v) for u, v in zip(a[0], b[0])]
        inside, weights, outside = [delta(u, v) for u, v in zip(a[1:], b[1:])]
        print('layer', i+1, 'raw QK', raw, 'inside scores', inside, 'inside weights',
              weights, 'scores against old keys', outside)
        if i == 0:
            assert inside < 1e-12


def gradients(net, prompt="甲乙"):
    x, y = batch((prompt,))

    def evaluate(n, stop):
        m = deepcopy(net)
        if n:
            a, kv = m(x[:, :n])
            b, _ = m(x[:, n:], cut(kv) if stop else kv)
            z = torch.cat([a, b], 1)
        else:
            z, _ = m(x)
        obj = loss(z[:, 2:], y)
        obj.backward()
        grad = torch.cat([p.grad.flatten() for p in m.parameters()])
        assert grad.numel() == 5616
        with torch.no_grad():
            for p in m.parameters():
                p.add_(p.grad, alpha=-.1)
            after = m(x)[0][:, 2:]
            prob = after[0, 0].softmax(-1)[y[0, 0]]
        return obj.detach(), grad, prob.item(), loss(after, y).item()

    baseline, ref, p, updated = evaluate(0, False)
    print('whole', 'norm', ref.norm().item(), 'updated p', p, 'updated NLL', updated)
    for n in (1, 2, 3):
        torch.testing.assert_close(evaluate(n, False)[1], ref)
        obj, g, p, updated = evaluate(n, True)
        torch.testing.assert_close(obj, baseline)
        diff = (g-ref).abs()
        print(n, 'cut norm', g.norm().item(), 'max abs', diff.max().item(),
              'relative', float(diff.norm()/ref.norm()), 'cos', F.cosine_similarity(g, ref, dim=0).item(),
              'updated p', p, 'updated NLL', updated)


if __name__ == '__main__':
    args = options(question=True)
    net = load(args.snapshot)
    ablate(net)
    wrong_mask(net)
    leak_by_layer(net)
    if args.snapshot.resolve() == SNAPSHOT.resolve():
        phases()  # Separate, fixed chapter 9 RoPE checkpoint
    gradients(net, args.prompt)
