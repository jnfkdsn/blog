"""Closed difference constraints. D[u,v] bounds v-u. O is fixed to zero.

A State stores a conjunction of edges. Closing it either produces a nonempty
matrix or raises NegativeCycle with a list of input edges. No bottom sentinel
is used; a caller can discard that branch.
"""
from itertools import product
from math import inf


class NegativeCycle(ValueError):
    def __init__(self, edges):
        self.edges = edges
        super().__init__(f"cycle {edges}, weight {sum(w for u,v,w in edges)}")


class State:
    def __init__(self, names, edges=()):
        self.nodes = a = ("O",) + tuple(names)
        if len(set(a)) != len(a):
            raise ValueError("duplicate or reserved name")
        self.d = d = {(u,v): 0 if u == v else inf for u,v in product(a, repeat=2)}
        self.paths = path = {k: () for k in d}
        self.input_edges = list(edges)
        for u, v, w in self.input_edges:
            if type(w) is not int:
                raise ValueError("integer weights required")
            if w < d[u,v]:
                d[u,v], path[u,v] = w, ((u,v,w),)
                if u == v:
                    raise NegativeCycle(path[u,v])
        # paths are kept for teaching, not needed for computing the bounds
        for k in a:
            for u, v in product(a, repeat=2):
                if d[u,k] == inf or d[k,v] == inf:
                    continue
                candidate = d[u,k]+d[k,v]
                if candidate < d[u,v]:
                    d[u,v] = candidate
                    path[u,v] = path[u,k]+path[k,v]
                    if u == v and candidate < 0:
                        raise NegativeCycle(path[u,v])

    def edges(self):
        return [(u,v,w) for (u,v),w in self.d.items() if u != v and w != inf]

    def with_guard(self, u, v, w):
        return State(self.nodes[1:], self.input_edges+[(u,v,w)])

    def forget(self, x):
        if x not in self.nodes[1:]:
            raise ValueError("expected a variable to forget")
        return State(self.nodes[1:], [(u,v,w) for u,v,w in self.edges() if x not in (u,v)])

    def assign(self, x, y, k):
        """x := y + k (use O for a constant assignment)."""
        if x not in self.nodes[1:] or y not in self.nodes or type(k) is not int:
            raise ValueError("expected x := y + integer")
        if x == y:
            edges = [(u,v,w+k*(v==x)-k*(u==x)) for u,v,w in self.edges()]
        else:
            edges = self.forget(x).edges()+[(y,x,k),(x,y,-k)]
        return State(self.nodes[1:], edges)

    def join(self, other):
        if self.nodes != other.nodes:
            raise ValueError("use the same variables in the same order")
        edges = []
        for (u,v),w in self.d.items():
            bound = max(w, other.d[u,v])
            if u != v and bound != inf:
                edges.append((u,v,bound))
        return State(self.nodes[1:], edges)

    def accepts(self, **values):
        if set(values) != set(self.nodes[1:]) or any(type(v) is not int for v in values.values()):
            raise ValueError("expected one integer per variable")
        values["O"] = 0
        return all(values[v]-values[u]<=w for u,v,w in self.edges())


def alternating(steps, feed_closed):
    """One ordinary iteration, then compare two widening histories.

    Head: if x == y then x += 1 else y += 1. The invariant 0 <= x-y <= 1
    makes x-y >= 1 the only remaining alternative. Both branches stay feasible.
    The returned list is a finite prefix, not a convergence test.
    """
    state = State("xy", [("O","x",1), ("O","y",0), ("y","O",0),
                         ("x","y",0), ("y","x",1)])
    history = state.d
    rows = []
    for _ in range(steps):
        eq = state.with_guard("y","x",0).assign("x","x",1)
        gt = state.with_guard("x","y",-1).assign("y","y",1)
        incoming = state.join(eq).join(gt)
        raw = {k: old if incoming.d[k]<=old else inf for k,old in history.items()}
        state = State("xy", [(u,v,b) for (u,v),b in raw.items() if b != inf])
        rows.append(((raw["O","x"],raw["O","y"]), (state.d["O","x"],state.d["O","y"])))
        history = state.d if feed_closed else raw
    return rows


if __name__ == "__main__":
    a = State("zyx", [("z","y",2), ("y","x",3)])
    print("x-z <=", a.d["z","x"], "via", a.paths["z","x"])
    for bound in [-5,-6]:
        try:
            t = a.with_guard("x","z",bound)
            print("z-x <=", bound, "accepts (0,2,5)", t.accepts(z=0,y=2,x=5))
        except NegativeCycle as error:
            print("z-x <=", bound, error)
    print("forget y", a.forget("y").edges())
    print("y := z+1", a.assign("y","z",1).edges())
    print("y := y+1", a.assign("y","y",1).edges())
    b = State("zyx", [("z","y",4), ("y","x",1)])
    print("joined", a.join(b).edges())
    for feedback in [True, False]:
        print("history", "closed" if feedback else "raw")
        for raw, closed in alternating(4, feedback):
            print(" widened", raw, "closed", closed)
