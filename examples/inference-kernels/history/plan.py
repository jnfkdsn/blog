"""CPU reconstruction of the two pinned FlashMLA schedulers on nonempty requests."""
from itertools import accumulate, product
from math import ceil, log, log2, exp
from random import Random


def dense_gate(arch='sm90a', page=64, heads=64, kv=1, qk=576, v=512):
    if arch != 'sm90a':
        return 'arch'
    if page != 64 or kv <= 0 or heads <= 0 or heads % kv:
        return 'page/heads'
    if qk not in (512, 576) or v != 512:
        return 'API shape'
    if qk != 576:
        return 'kernel Config'
    return 'checked subset OK'


def sparse_gate(main, extra=None, arch='sm100f', heads=64, qk=512, kv=1):
    if arch != 'sm100f' or heads not in (64, 128) or qk != 512 or kv != 1:
        return 'arch/shape'
    if main != 528 or extra not in (None, 528, 288):
        return 'layout'
    return 'checked subset OK'


def partition(blocks, parts, cost):
    """Represent live ranges by (request, inclusive begin, exclusive end, ordinal)."""
    assert parts > 0 and all(n > 0 for n in blocks)
    payload = ceil(sum(n+cost for n in blocks)/parts) + cost
    counts, plans = [0]*len(blocks), []
    req = begin = 0
    for _ in range(parts):
        room, work = payload, []
        while req < len(blocks) and room > cost:
            end = min(blocks[req], begin+room-cost)
            work.append((req, begin, end, counts[req]))
            counts[req] += 1
            room -= end-begin+cost
            if end < blocks[req]:
                begin = end
                break
            req, begin = req+1, 0
        plans.append(work)
    assert req == len(blocks)
    return payload, plans, list(accumulate(counts, initial=0))


def dense(lengths, sms, queries=2, heads=64, kv=1):
    assert dense_gate(heads=heads, kv=kv) == 'checked subset OK'
    assert min(lengths) >= queries > 0
    parts = max(1, sms//kv//ceil(queries*(heads//kv)/64))
    return partition([ceil(n/64) for n in lengths], parts, 5)


def sparse(lengths, extra, capacities, sms, heads, queries=1, invariant=False):
    assert heads in (64, 128) and len(lengths) == len(extra)
    assert all(0 <= a <= capacities[0] and 0 <= b <= capacities[1] for a,b in zip(lengths,extra))
    if invariant or sum(capacities) <= 640:
        return 'no split'
    blocks = [ceil(max(1, a)/64)+ceil(b/64) for a,b in zip(lengths,extra)]
    return partition(blocks, max(1, sms//queries//(heads//64)), 5 if heads==64 else 3)


def local(scores, values):
    if not scores:
        return 0., -float('inf')
    m = max(scores)
    w = [exp(z-m) for z in scores]
    return sum(a*b for a,b in zip(w,values))/sum(w), (m+log(sum(w)))/log(2)


def merge(chunks):
    m = max(l for _,l in chunks)
    assert m != -float('inf')
    w = [2**(l-m) for _,l in chunks]
    return sum(y*p for (y,_),p in zip(chunks,w))/sum(w), (m+log2(sum(w)))*log(2)


def audit(lengths, sms):
    payload, plan, ptr = dense(lengths, sms)
    slots = [None]*ptr[-1]
    for part in plan:
        for r, a, b, t in part:
            assert slots[ptr[r]+t] is None
            slots[ptr[r]+t] = (a, b)
    rng = Random(182)
    for r, length in enumerate(lengths):
        spans = slots[ptr[r]:ptr[r+1]]
        assert [i for a,b in spans for i in range(a,b)] == list(range(ceil(length/64)))
        for visible in [length-1, length]:
            x = [rng.uniform(-80, 80) for _ in range(visible)]
            y = [rng.random() for _ in x]
            # Keep even the structurally empty last part.
            seg = [local(x[a*64:b*64], y[a*64:b*64]) for a,b in spans]
            out, log_z = merge(seg)
            ref, l2 = local(x,y)
            assert abs(out-ref) < 2e-12 and abs(log_z-l2*log(2)) < 2e-12
    return payload, plan, ptr


if __name__ == '__main__':
    print('dense', audit([129,961,193],8))
    print('same table capacity, shorter row', audit([129,897,193],8))
    print('empty local part', audit([65],16))
    print('native boundary', dense_gate(qk=512), dense_gate(v=576), dense_gate(arch='sm89'))
    print('sparse boundary', sparse_gate(528,288), sparse_gate(288), sparse_gate(656))
    for cap in [(128,512),(128,576)]:
        print('sparse', cap, sparse([65,64], [63,0], cap, 16, 64))
    for sizes in product((2, 64, 65, 135, 513), repeat=3):
        for sms in [2, 8, 132]:
            audit(sizes, sms)
    print('375 plans checked, two visible lengths per request')
