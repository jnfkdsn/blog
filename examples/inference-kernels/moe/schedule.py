"""Independent job enumerator and a discrete, equal-speed worker model."""
from itertools import accumulate
from bisect import bisect_right
from math import ceil

CASES = {"even": [16]*16, "few": [112,80,64]+[0]*13, "split": [17]*8+[15]*8}


def jobs(count, M=16, cols=8):
    rows = list(accumulate(count, initial=0))
    end = list(accumulate(ceil(n/M)*cols for n in count))
    table = []
    for j in range(end[-1]):
        e = bisect_right(end, j)
        i, col = divmod(j - (end[e-1] if e else 0), cols)
        table.append((e, rows[e]+i*M, min(M, count[e]-i*M), col))
    return table


def assign(cost, P, policy, width=1, fee=0):
    done, ids = [0]*P, [[] for _ in range(P)]
    for i in range(0, len(cost), width):
        if policy == 'stripe':
            w = i % P
        elif policy == 'range':
            w = i // ceil(len(cost)/P)
        else:
            w = min(range(P), key=lambda q: done[q])
            done[w] += fee
        ids[w].extend(range(i, min(i+width, len(cost))))
        done[w] += sum(cost[i:i+width])
    return ids, done


def from_trace(path):
    import json
    from collections import Counter
    from pathlib import Path
    routes = json.loads(Path(path).read_text())['requests']['code']['routes']
    for segment in (len(routes), 16, 8):
        blocks = [Counter(e for row in routes[i:i+segment] for e in row)
                  for i in range(0, len(routes), segment)]
        print('segment', segment, 'nonempty', [len(b) for b in blocks])
        for height in (8,16,32):
            sizes = [len(jobs(list(b.values()), height, 1)) for b in blocks]
            print('block', height, 'per call', sizes, 'total', sum(sizes))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        from_trace(sys.argv[1])
        sys.exit(0)
    for label, hist in CASES.items():
        tiles = jobs(hist)
        assert sum(hist) == 256 and sum(r for e, p, r, j in tiles) == 256*8
        print(label, len(tiles), "last", tiles[-1])
    for cost in ([6]*4+[1]*8, [6,1,1]*4):
        for mode, width in [('range',1), ('stripe',1), ('claim',1), ('claim',3)]:
            ids, done = assign(cost, 3, mode, width, .25)
            print(mode, width, ids, done, max(done))
