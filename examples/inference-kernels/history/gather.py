"""Absorbed MLA in FP16 on SM89. The same main kernel consumes dense or sparse physical slots."""
import argparse
import json
import math

import torch
import triton
import triton.language as tl

from timing import device, measure


@triton.jit
def _partial(Q, CACHE, IDS, LOCAL, LSE, scale,
             H: tl.constexpr, N: tl.constexpr, PART: tl.constexpr,
             G: tl.constexpr, B: tl.constexpr):
    # Each program owns G heads for a slice of the slot list. 512+64 per cache row.
    h = tl.program_id(0)*G + tl.arange(0, G)
    s = tl.program_id(1)
    i = tl.arange(0, 512)
    r = tl.arange(0, 64)
    q = tl.load(Q + h[:, None]*576 + i[None, :])
    qr = tl.load(Q + h[:, None]*576 + 512 + r[None, :])
    peak = tl.full((G,), -float('inf'), tl.float32)
    den = tl.zeros((G,), tl.float32)
    num = tl.zeros((G, 512), tl.float32)
    for start in tl.range(s*PART, tl.minimum((s+1)*PART, N), B):
        j = start + tl.arange(0, B)
        slot = tl.load(IDS + j, j < N, -1)
        valid = slot >= 0
        base = tl.maximum(slot, 0)*576
        z = tl.load(CACHE + base[:, None] + i[None, :], valid[:, None], 0.)
        kr = tl.load(CACHE + base[:, None] + 512 + r[None, :], valid[:, None], 0.)
        logits = tl.dot(qr, tl.trans(kr))
        logits = tl.dot(q, tl.trans(z), logits)*scale
        logits = tl.where(valid[None, :], logits, -float('inf'))
        peak1 = tl.maximum(peak, tl.max(logits, 1))
        finite = tl.where(peak1 == -float('inf'), 0., peak1)
        beta = tl.exp(peak-finite)
        w = tl.exp(logits-finite[:, None])
        den = den*beta + tl.sum(w, 1)
        num = tl.dot(w.to(tl.float16), z, num*beta[:, None])
        peak = peak1
    norm = tl.where(den > 0., den, 1.)
    tl.store(LOCAL + (s*H + h[:, None])*512 + i[None, :], num/norm[:, None])
    tl.store(LSE + s*H + h, peak + tl.log(norm))


@triton.jit
def _finish(LOCAL, LSE, Y, TOTAL, H: tl.constexpr, S: tl.constexpr):
    h = tl.program_id(0)
    i = tl.arange(0, 512)
    s = tl.arange(0, S)
    lse = tl.load(LSE + s*H + h)
    peak = tl.max(lse, 0)
    # Caller guarantees at least one live entry per complete list.
    weight = tl.exp(lse-peak)
    mass = tl.sum(weight, 0)
    y = tl.load(LOCAL + (s[:, None]*H + h)*512 + i[None, :])
    tl.store(Y + h*512 + i, tl.sum(y*weight[:, None], 0)/mass)
    tl.store(TOTAL + h, peak + tl.log(mass))


def kernel(q, cache, ids, splits=8, group=16, tile=16):
    h, n = q.size(0), ids.numel()
    assert h % group == 0 and group in (16, 32) and splits in (1, 2, 4, 8, 16, 32)
    assert q.shape == (h, 576) and cache.ndim == 2 and cache.size(1) == 576
    assert q.dtype == cache.dtype == torch.float16 and ids.dtype == torch.int32
    assert ids.ndim == 1 and cache.shape[0]*576 < 2**31
    assert all(t.is_contiguous() and t.is_cuda and t.device == q.device for t in (q, cache, ids))
    # Validate the slots outside timed regions. IDs regenerated on device below are
    # always indices of a length-L permutation. Never pass arbitrary raw indices.
    validate(ids, len(cache))
    local = torch.empty((splits, h, 512), device=q.device)
    lse = torch.empty((splits, h), device=q.device)
    y, total = torch.empty_like(local[0]), torch.empty_like(lse[0])
    assert tile in (16, 32)
    part = triton.cdiv(n, splits*tile)*tile
    def run():
        _partial[(h//group, splits)](
            q, cache, ids, local, lse, 192**-.5, h, n, part, group, tile,
            num_warps=4, num_stages=1)
        if splits == 1:
            return local[0], lse[0]
        _finish[(h,)](local, lse, y, total, h, splits, num_warps=4)
        return y, total
    return run


def validate(ids, length):
    live = ids[ids >= 0]
    if (ids < -1).any() or live.numel() == 0 or (live >= length).any():
        raise ValueError('use -1 for padding and include at least one valid slot')
    if live.numel() != live.unique().numel():
        raise ValueError('duplicate slot')


def reference(q, cache, slots):
    # Double, direct score matrix. For the sparse check the caller passes logical rows.
    kv = cache[slots[slots >= 0].long()].double()
    logits = (q.double() @ kv.T) / math.sqrt(192)
    return logits.softmax(-1) @ kv[:, :512], logits.logsumexp(-1)


def check(run, expected):
    y, lse = run()
    e, z = expected
    rel = ((y-e).norm()/e.norm()).item()
    peak = (lse-z).abs().max().item()
    assert rel < .002 and peak < .0001, (rel, peak)
    return dict(relative=rel, max_lse=peak)


def problem(length=32768, top=2048, heads=128):
    # Independent synthetic index queries and keys; all positions are visible.
    torch.manual_seed(312)
    def normal(*shape):
        return torch.randn(shape, dtype=torch.float16, device='cuda')
    q = normal(heads, 576)
    q[:, :512].mul_(.5)
    logical = normal(length, 576)
    perm = torch.randperm(length//64, device='cuda', dtype=torch.int32)
    j = torch.arange(length, device='cuda', dtype=torch.int32)
    physical = perm[j//64]*64 + j%64
    cache = torch.empty_like(logical)
    cache[physical.long()] = logical
    index_q, index_k = normal(64, 128), normal(length, 128)
    coeff = torch.randn(64, 1, device='cuda')
    def score():
        return ((index_q @ index_k.T).float().relu()*coeff).sum(0)
    def choose():
        return score().topk(top, sorted=True).indices
    chosen = choose()
    ids = physical[chosen]
    return q, logical, cache, physical, chosen, ids, score, choose


def main(profile):
    rec = dict(device=device(2300), triton=triton.__version__)
    q, logical, cache, page, pos, ids, score, choose = problem()
    sparse = reference(q, logical, pos)
    dense = reference(q, logical, torch.arange(len(logical), device='cuda'))
    rec['dropped'] = ((sparse[0]-dense[0]).norm()/dense[0].norm()).item()
    perm, p = ids.sort()
    random = ids[torch.randperm(len(ids), device='cuda')]
    rows = {'score':ids, 'physical':perm, 'logical':page[pos.sort().values],
            'random':random, 'dense':page}
    for name, v in rows.items():
        if name != 'dense':
            assert torch.equal(v.sort().values, perm)
    if profile:
        run = kernel(q, cache, rows[profile])
        check(run, dense if profile == 'dense' else sparse)
        for _ in range(5):
            run()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for _ in range(8):
            run()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    rec['edge'] = {}
    for n in [1, 31, 33, 65, 511, 2047]:
        padded = torch.cat([torch.full((35,), -1, device='cuda', dtype=torch.int32), ids[:n]])
        rec['edge'][n] = check(kernel(q, cache, padded, 8), reference(q, logical, pos[:n]))
    rec['checks'], rec['times'] = {}, {}
    runs = {}
    for s in [1, 8, 32]:
        for g in [16, 32]:
            for order in ['score', 'dense']:
                name = f'{order}-{g}x{s}'
                runs[name] = kernel(q, cache, rows[order], s, g)
                rec['checks'][name] = check(runs[name], dense if order=='dense' else sparse)
    rec['times']['split'] = measure(runs)
    orders = {k:kernel(q, cache, v) for k, v in rows.items() if k != 'dense'}
    for k, f in orders.items():
        rec['checks'][k] = check(f, sparse)
    rec['times']['order'] = measure(orders)
    dynamic = torch.empty_like(ids)
    dynamic.copy_(ids)
    use = kernel(q, cache, dynamic)
    def select():
        return page[choose()]
    def end_to_end():
        dynamic.copy_(select())
        return use()
    def reorder():
        dynamic.copy_(ids.sort().values)
        return use()
    def all_sorted():
        dynamic.copy_(select().sort().values)
        return use()
    assert torch.equal(select(), ids)
    rec['gap'] = (score().sort(descending=True).values[2047:2049]).tolist()
    assert rec['gap'][0] > rec['gap'][1]
    cases = dict(scores=score, through_ids=select, fixed=orders['score'], sort_read=reorder,
                 top_read=end_to_end, top_sort_read=all_sorted, dense=runs['dense-16x8'])
    for k in ['sort_read', 'top_read', 'top_sort_read']:
        rec['checks'][k] = check(cases[k], sparse)
    rec['times']['pipeline'] = measure(cases)
    print(json.dumps(rec, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['score','random','physical','logical','dense'])
    main(parser.parse_args().profile)
