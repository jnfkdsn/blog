"""Logical KV tiles, physical offsets and a serial copy/compute queue."""
from collections import Counter
from itertools import pairwise, product


def cuts(a, b, end):
    return list(pairwise(sorted(set(range(0, end, a)) | set(range(0, end, b)) | {end})))


def exchange(src_page=8, dst_page=6, spread=True, transpose=True):
    # Source PP2 x TP2, two usable copies per shard. Destination PP4 x TP4.
    # Physical block numbers run backwards on both ends; address unit = 128 floats.
    src, dst, pairs = Counter(), set(), []
    target = {}
    for i, j in cuts(14, 7, 28):
        for a, b in cuts(4, 2, 8):
            copy = (a//2) % 2 if spread else 0
            p, d = (i//14, a//4, copy), (i//7, a//2)
            for u, v in cuts(src_page, dst_page, 27):
                spans = []
                for l, kv, h, t in product(range(i,j), range(2), range(a,b), range(u,v)):
                    s = 26//src_page - t//src_page
                    r = 26//dst_page - t//dst_page
                    x = ((s*2 + kv)*4 + h%4)*src_page + t%src_page
                    if transpose:
                        y = ((r*dst_page + t%dst_page)*2 + kv)*2 + h%2
                    else:
                        y = ((r*2 + kv)*2 + h%2)*dst_page + t%dst_page
                    # Layers reside in distinct allocations.
                    if spans and (l,x,y) == spans[-1]:
                        spans[-1] = (l, x+1, y+1)
                    else:
                        spans.append((l, x+1, y+1))
                    unit = l, t, kv, h
                    assert unit not in dst and (d,l,y) not in target
                    dst.add(unit)
                    target[d,l,y] = (p,x)
                    src[p] += 512
                pairs.append(len(spans))
    assert len(dst) == 28*27*2*8
    # Independent inverse mapping, including the different number of local heads.
    for l, t, k, h in dst:
        r = 26//dst_page - t//dst_page
        off = (t%dst_page*4 + k*2 + h%2 if transpose
               else (k*2+h%2)*dst_page + t%dst_page)
        p, x = target[(l//7,h//2),l,r*dst_page*4 + off]
        j, loc = divmod(x, src_page)
        assert p[:2] == (l//14, h//4)
        assert (26//src_page-j//8)*src_page + loc == t and j%8 == 4*k+h%4
    return len(pairs), sum(pairs), sum(src.values()), max(src.values())


def pipeline(slots, wire=3, copy=1, compute=4, groups=4, source=None, token=0):
    if source is None:
        source = [0]*groups
    end = free = 0
    reuse, trace = [0]*slots, []
    for i in range(groups):
        start = max(reuse[i % slots], end, source[i])
        end = start + wire
        install = max(end, free)
        reuse[i % slots] = install + copy
        free = max(install + copy, token) + compute
        trace.append((start, end, install, install + copy, free))
    return trace


if __name__ == "__main__":
    print("source, destination, spread, transpose -> tiles, runs, bytes, max source")
    for args in [(8,6,False,True), (8,6,True,True), (8,8,True,True), (8,8,True,False)]:
        print(args, exchange(*args))
    for slots in (1, 2, 4):
        print(slots, pipeline(slots), pipeline(slots, wire=7))
    for releases in ([3,6,9,12], [12]*4):
        print("P ready", releases, "D", pipeline(2, source=releases, token=12))
