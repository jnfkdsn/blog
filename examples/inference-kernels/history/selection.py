"""Causal selection on logical positions, then translation. No tensor package needed."""
from math import exp
from heapq import nsmallest


def select(scores, length, k):
    # A deterministic logical tie rule. Mask before selection.
    return nsmallest(min(length,k),range(length),key=lambda j:(-scores[j],j))


def slots(ids, table, page_size, length):
    # Only -1 denotes padding. Don't let Python count from the end of the table.
    if page_size <= 0 or not 0 <= length <= page_size*len(table):
        raise ValueError('visible prefix does not fit the table')
    if any(not -1 <= j < length for j in ids):
        raise ValueError('position outside visible prefix')
    return [-1 if j == -1 else table[j//page_size]*page_size+j%page_size for j in ids]


def attend(rows):
    peak = max(s for s,v in rows)
    w = [exp(s-peak) for s,v in rows]
    return sum(a*v for a,(_,v) in zip(w,rows))/sum(w)


if __name__=='__main__':
    score = [0,7,1,5,2,5,3,9,50]
    logical = [(0.,float(j)) for j in range(len(score))]
    for t in [1,6,7]:
        ids = select(score,t+1,3)
        for pages in [[2,0,1],[0,2,1]]:
            mem = [None]*12
            for s,v in zip(slots(range(t+1),pages,4,t+1),logical):
                mem[s] = v
            padded = ids + [-1]*(3-len(ids))
            addr = slots(padded,pages,4,t+1)
            assert addr[len(ids):] == [-1]*(3-len(ids))
            got = attend([mem[j] for j in sorted(addr) if j != -1])
            assert got==attend([logical[j] for j in ids])
            print('query',t,ids,addr,got)
    for j in (-2, 2, 8):
        try:
            slots([j], [2,0,1], 4, 2)
        except ValueError:
            continue
        raise AssertionError('out-of-prefix input was accepted')
    a, b = logical[1], logical[7]
    print('two entries and one repeated',attend([a,b]),attend([a,b,b]))
    print('different keys with same output',attend([logical[4]]),attend([a,b]))
