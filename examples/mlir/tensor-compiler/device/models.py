"""Index, dependency and capacity models. No MLIR or hardware needed."""
from collections import defaultdict
from graphlib import TopologicalSorter


def exchange(n, pad=0):
    x = list(range(1, n+1))
    y = [None]*n
    for b in range((n+3)//4):
        tile = [x[i] if i < n else pad for i in range(4*b, 4*b+4)]
        for t in range(4):
            i = 4*b+t
            if i < n:
                y[i] = tile[(t+1)%4]
    return y


def direct(n, pad=0):
    return [i-2 if i%4 == 3 else (i+2 if i+1 < n else pad) for i in range(n)]


def guarantees(rows, slots, *, publish=True, release=True, drain=True):
    """Project one slot onto its writer and a different reader.

    I = issue, D = copy done, W = writer passes wait, R = neighbour reads.
    Add only the edges guaranteed by this schedule. A missing edge is a
    missing proof, not a prediction that the device will produce bad data.
    """
    assert rows > 0 and slots > 0
    before = defaultdict(set)
    def edge(a, b):
        before[b].add(a)
    counts = []
    for r in range(rows):
        before[('R', r)]  # present even when all cross-thread edges are removed
        edge(('I', r), ('D', r))
        if r:
            edge(('I', r-1), ('I', r))
            edge(('W', r-1), ('W', r))
            edge(('R', r-1), ('R', r))
        if r >= slots:
            edge(('W', r-slots), ('I', r))
            if release:
                edge(('R', r-slots), ('I', r))
        issued = min(r+slots, rows)
        pending = issued-r-1 if drain else slots-1
        counts.append(pending)
        edge(('I', issued-1), ('W', r))
        for j in range(issued-pending):
            edge(('D', j), ('W', r))
        if publish:
            edge(('W', r), ('R', r))
    order = {}
    for b in TopologicalSorter(before).static_order():
        order[b] = set(before[b])
        for a in before[b]:
            order[b].update(order[a])
    early = [r for r in range(rows) if ('D', r) not in order[('R', r)]]
    reuse = [r for r in range(rows-slots) if ('R', r) not in order[('I', r+slots)]]
    return counts, early, reuse


def budget(m, n, k):
    """One FP16 tile, FP32 C. Trace Macro/params.h and tile/mma_tile.h on V220."""
    assert min(m,n,k) > 0
    up = lambda x: (x+15)//16*16
    M,N,K = map(up, (m,n,k))
    # Nominal tile equals rounded (M,N,K); two L1 slots, one L0C.
    l1 = 2 * (2*(M+N)*K)
    l0c = 4*M*N
    chunk = min(16384//M//16*16, 16384//N//16*16)
    if not chunk or l1 > 512*1024 or l0c > 128*1024:
        return (M,N,K), (l1,l0c), chunk, None
    parts = []
    for offset in range(0,k,chunk):
        actual = min(chunk,k-offset)
        padded = up(actual)
        assert 2*max(M,N)*padded <= 32768
        parts.append((actual,padded))
    return (M,N,K), (l1,l0c), chunk, parts


def report():
    lines = []
    for n in range(258):
        assert exchange(n) == direct(n)
        changed = [i for i,(a,b) in enumerate(zip(exchange(n),exchange(n,-7))) if a!=b]
        assert changed == ([n-1] if n%4 else [])
    lines.append(f"n=10 {exchange(10)}; lengths 0..257 and pad change OK")
    for n in (1,2,3,5,12):
        for s in (1,2,3):
            counts, early, reuse = guarantees(n,s)
            assert not early and not reuse
            assert guarantees(n,s,publish=False)[1] == list(range(n))
            assert guarantees(n,s,release=False)[2] == list(range(n-s))
            assert guarantees(n,s,drain=False)[1] == list(range(max(n-s+1,0),n))
    for s in (1,2,3):
        counts, *_ = guarantees(5,s)
        lines.append(f"5 rows, {s} slots: {16*s} bytes, waits {counts}")
    for flag in ("publish","release","drain"):
        _, early, reuse = guarantees(3,2,**{flag:False})
        lines.append(f"without {flag}: readiness unproved {early}, reuse unproved {reuse}")
    for m,n,k in [(128,128,145),(128,129,145),(128,256,145),(129,256,145),(128,256,337)]:
        shape, size, chunk, parts = budget(m,n,k)
        lines.append(f"M,N,K={(m,n,k)} rounded={shape} L1-pair,L0C(bytes)={size} Klimit={chunk} parts={parts}")
    assert budget(128,256,145)[3] == [(64,64),(64,64),(17,32)]
    assert budget(129,256,145)[3] is None
    assert budget(128,256,337)[3] is None
    # Solve the two per-bank inequalities independently by enumeration.
    for m in (16,31,97,128,257):
        for n in range(1,260):
            (M,N,K),_,bound,parts = budget(m,n,145)
            feasible = [t for t in range(16,1025,16) if 2*M*t <= 32768 and 2*N*t <= 32768]
            assert bound == max(feasible, default=0)
            if parts:
                assert sum(a for a,_ in parts)==145 and sum(p for _,p in parts)==K
    return '\n'.join(lines)+'\n'


if __name__ == "__main__":
    print(report(),end='')
