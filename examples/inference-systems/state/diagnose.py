"""Separate a single head's error from the effects of writing one altered row."""

import argparse
import json
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from collect import (Forward, attend, dense, load, cases, distance, FORCED, MIB)
from history import bounds, choose, encode, leading, quota, PAGE
from transformers import AutoTokenizer


def local(q, keys, values):
    # One reference layer. Keep query heads distinct even if they use the same keys.
    h, length, d = keys.shape
    x = q.double().reshape(h, -1, d)
    def scores(k):
        return (x @ k.double().transpose(1, 2)) / d**0.5
    s = scores(keys)
    p = s.softmax(-1)
    y = p @ values.double()
    def relative(diff):
        return diff.norm(dim=-1) / y.norm(dim=-1)
    def array(t):
        return t.flatten().tolist()
    def changed(name, bits, n, key_channel, val_channel):
        def quant(a, channel):
            packed = encode(a[:, :n], bits, channel)
            tail = a[:, n:]
            count = sum(t.nbytes for t in packed.tensors()) + tail.nbytes
            return torch.cat([packed.decode(a.dtype), tail], 1), count
        k, bk = quant(keys, key_channel)
        v, bv = quant(values, val_channel)
        t = scores(k)
        a = t.softmax(-1)
        delta = t-s
        dv = v.double()-values.double()
        err_key = (a-p) @ values.double()
        err_val = a @ dv
        diff = a @ v.double() - y
        torch.testing.assert_close(diff, err_key + err_val, atol=1e-9, rtol=1e-9)
        tv = (a-p).abs().sum(-1)*0.5
        spread = delta.amax(-1)-delta.amin(-1)
        assert (tv <= spread/4+1e-10).all()
        return dict(name=name, bits=bits, n=n, per_layer=bk+bv, spread=array(spread),
                    tv=array(tv), key_only=array(relative(err_key)),
                    val_only=array(relative(p @ dv)), joint=array(relative(diff)))
    assert length == 4096
    return [
        changed("feature", 2, 3968, True, True),
        changed("position", 2, 3968, False, False),
        changed("mixed", 2, 3968, True, False),
        changed("equal2", 2, 3168, True, False),
        changed("equal4", 4, 3744, True, False),
        changed("four", 4, 3968, True, False),
        changed("eight", 8, 3968, True, False),
    ]


def omitted(q, k, v):
    h, length, d = k.shape
    n = leading(length-1)
    m = quota(n)
    x = q.reshape(h, -1, d)
    extrema = bounds(k[:, :n])
    pages = choose(x, extrema, m)
    s = (x.double() @ k.double().transpose(1, 2)) / d**0.5
    p = s.softmax(-1)
    y = p @ v.double()
    rad = v.double().norm(dim=-1).amax(1)[:, None]
    # In double precision recompute the geometric bound for diagnostics.
    lo, hi = [t.double()[:, None] for t in extrema]
    a = x.double()[:, :, None]
    cap = torch.maximum(a*lo, a*hi).sum(-1) / d**0.5
    assert (cap+1e-10 >= s[:, :, :n].unflatten(2, (-1, PAGE)).amax(-1)).all()
    def estimate(chosen):
        kept = torch.zeros((h, n//PAGE), device=q.device, dtype=torch.bool)
        kept.scatter_(1, chosen, True)
        visible = torch.ones(h, length, device=q.device, dtype=torch.bool)
        visible[:, :n] = kept.repeat_interleave(PAGE, dim=-1)
        kept_score = s.masked_fill(~visible[:, None], -torch.inf)
        miss = p.masked_fill(visible[:, None], 0).sum(-1)
        logu = cap.masked_fill(kept[:, None], -torch.inf).logsumexp(-1) + torch.tensor(
            float(PAGE), dtype=torch.double, device=q.device).log()
        cert = (logu-kept_score.logsumexp(-1)).sigmoid()
        diff = (kept_score.softmax(-1) @ v.double()-y).norm(dim=-1)
        assert (miss <= cert+1e-9).all() and (diff <= 2*rad*miss+1e-9).all()
        return {key:t.flatten().tolist() for key, t in
                dict(mass=miss, certificate=cert, normalized=diff/(2*rad)).items()}
    last = torch.arange(n//PAGE-m, n//PAGE, device=q.device).expand(h, m)
    return dict(pages=n//PAGE, selected=m, select=estimate(pages), tail=estimate(last))


def intervention(net, g, length, following):
    # Overwrite the prompt end and forced suffix on every trial. No changes to the old prefix.
    def trial(which, capture=False):
        stats = {}
        def one(pos):
            def change(i, q, k, v):
                view = g.store[i][:, 0, :, :pos+1]
                view[0, :, pos].copy_(k[0])
                view[1, :, pos].copy_(v[0])
                keys, values = view.unbind()
                if pos == length and i == which:
                    n = leading(pos)
                    prefix = encode(keys[:, :n], 2, True).decode(keys.dtype)
                    keys = torch.cat([prefix, keys[:, n:]], 1)
                if capture and pos == length and i in (7, 15, 23):
                    stats[i] = omitted(q, keys, values)
                return attend(q, keys, values)
            z = Forward([(g, pos, pos+1)], paged=change)(net)
            return z.float().softmax(-1)[0]
        g.ids[0, length+1:length+1+len(following)] = torch.as_tensor(following, device=g.ids.device)
        prob = torch.stack([one(pos) for pos in range(length, length+1+len(following))])
        new = torch.stack([t[:, 0, :, length] for t in g.store])
        return prob, new, stats
    ref, old, stats = trial(None, True)
    trace = []
    for idx in (7, 15, 27, None):
        prob, new, _ = trial(idx)
        delta = (new.float()-old.float()).abs().flatten(1).amax(1)
        if idx is None:
            assert torch.equal(new, old) and torch.equal(ref, prob)
        else:
            assert not delta[:idx+1].any()
            if idx == 27:
                assert torch.equal(ref[1:], prob[1:])
        trace.append(dict(layer=idx, tv=distance(ref, prob), changed=delta.tolist()))
    return dict(query=stats, pulse=trace, forced_ids=following, ref_top_mass=ref.amax(-1).tolist())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    net, _, _ = load(args.model)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    i, ids, _ = next(cases(tok, args.archive))
    torch.cuda.empty_cache()
    assert torch.cuda.mem_get_info()[0] > (len(ids)+32)*112*1024+1024*MIB
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        g = dense(net, ids[:4096])
        measured = {}
        def probe(i, q, k, v):
            view = g.store[i][:, 0, :, :4096]
            view[0, :, -1].copy_(k[0])
            view[1, :, -1].copy_(v[0])
            if i in (7, 15, 23):
                measured[i] = local(q, *view.unbind())
            return attend(q, *view.unbind())
        Forward([(g, 4095, 4096)], "none", paged=probe)(net)
        del g
        torch.cuda.empty_cache()
        full = dense(net, ids)
        following = tok.encode(FORCED, add_special_tokens=False)
        result = intervention(net, full, len(ids)-1, following)
    print(json.dumps(dict(index=i, layer=measured, **result), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
