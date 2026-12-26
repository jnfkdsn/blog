"""A ring plus an append-only list of complete groups. Standard library only."""
from dataclasses import dataclass
from math import exp, sin, cos, sqrt
from copy import deepcopy

WIDTH = 3


def raw(i):
    return [sin((i+1)*(d+1)) for d in range(WIDTH)]


def projection(i, branch, offset):
    value = [cos(.31*(i+1)*(d+2)+branch) for d in range(WIDTH)]
    gate = [2*sin(i+d*.7+branch)+offset*.01 for d in range(WIDTH)]
    return value, gate


def add(stat, pair):
    v, a = pair
    ans = []
    for (m,z,n), value, score in zip(stat,v,a):
        peak = max(m, score)
        scale, w = exp(m-peak), exp(score-peak)
        ans.append((peak, z*scale+w, n*scale+w*value))
    return ans


def empty():
    return [(-float('inf'),0.,0.)]*WIDTH


def oracle(ids, w, r, overlap):
    # Recompute the definition from the entire prefix, without any streaming statistics.
    recent = [raw(x) for x in ids[-w:]]
    complete = []
    for b in range(len(ids)//r):
        pairs = []
        if overlap and b:
            pairs.extend(projection(i,0,j) for j,i in enumerate(ids[(b-1)*r:b*r]))
        pairs.extend(projection(i,1,j) for j,i in enumerate(ids[b*r:(b+1)*r]))
        out = []
        for d in range(WIDTH):
            weights = [exp(g[d]) for _,g in pairs]
            out.append(sum(p[0][d]*a for p,a in zip(pairs,weights))/sum(weights))
        complete.append(out)
    return recent, complete


def query(groups, token):
    q = raw(token)
    items = sum(list(groups), [])
    weights = [exp(sum(a*b for a,b in zip(q,v))/sqrt(WIDTH)) for v in items]
    return [sum(z*v[j] for z,v in zip(weights,items))/(sum(weights)+exp(.3))
            for j in range(WIDTH)]


def diff(x, y):
    return max(abs(a-b) for a,b in zip(x,y))


@dataclass
class Stream:
    window: int
    ratio: int
    overlap: bool

    def __post_init__(self):
        self.n = 0
        self.ring = [None]*self.window
        self.closed = []
        self.now, self.following = empty(), empty()

    def append(self, token):
        self.ring[self.n%self.window] = (self.n, raw(token))
        self.now = add(self.now, projection(token,1,self.n%self.ratio))
        if self.overlap:
            self.following = add(self.following, projection(token,0,self.n%self.ratio))
        self.n += 1
        if self.n%self.ratio == 0:
            self.closed.append([a/z for _,z,a in self.now])
            self.now, self.following = self.following, empty()
        return query(self.visible(), token)

    def visible(self):
        live = []
        for i in range(max(0,self.n-self.window), self.n):
            pos, value = self.ring[i%self.window]
            assert pos == i
            live.append(value)
        return live, self.closed


def step(s, ids, token):
    y = s.append(token)
    ids.append(token)
    truth = oracle(ids,s.window,s.ratio,s.overlap)
    for got, target in zip(s.visible(),truth):
        assert len(got)==len(target)
        assert all(diff(a,b)<1e-12 for a,b in zip(got,target))
    e = diff(y,query(truth,token))
    assert e < 1e-12
    return e


def audit(w, r, overlap):
    s, ids, errors = Stream(w,r,overlap), [], []
    for token in range(2*max(w,r)+3):
        errors.append(step(s,ids,token))
        if s.n in [r-1,r,r+1,r+2,2*r-1]:
            # Two possible successors of the same partial state. Discard a draft,
            # then replay the accepted prefix from the untouched snapshot.
            draft, branch = deepcopy(s), deepcopy(s)
            d, b = ids.copy(), ids.copy()
            for t in [81,37,59]:
                errors.append(step(draft,d,t))
            for t in [81,12,55,7,16,22]:
                errors.append(step(branch,b,t))
            assert s.n==len(ids)
    print(w,r,overlap,len(errors),'reads, max error',max(errors))


if __name__=='__main__':
    audit(5,4,True)
    audit(128,4,True)
    audit(128,128,False)
    s = Stream(5,4,True)
    for t in range(6):
        s.append(t)
    snapshot = deepcopy(s)
    damaged = deepcopy(s)
    damaged.following = empty()
    for t in range(6,12):
        delta = diff(s.append(t), damaged.append(t))
        print('position', t, 'missing overlap difference', delta)
        assert (delta==0) == (t<11)
    draft = deepcopy(snapshot)
    for t in [81,37,59]:
        draft.append(t)
    # Accept the first draft row. Reducing length and removing the closed
    # group cannot restore overwritten slots or the partial accumulators.
    draft.n = snapshot.n + 1
    draft.closed = snapshot.closed.copy()
    stale = [j for j in range(draft.n-draft.window, draft.n)
             if draft.ring[j % draft.window][0] != j]
    assert stale == [2,3]
    try:
        draft.visible()
    except AssertionError:
        print('rollback to length', draft.n, 'stale positions', stale)
    else:
        raise AssertionError('unexpected rollback success')
