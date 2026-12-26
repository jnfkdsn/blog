"""Steensgaard's conditional joins for the data-pointer fragment.

Each location starts as ref(target). A target is an untyped ECR (bottom)
until joined with a location or forced to have reference structure.
There is no component for function values. See POPL 1996, Figs. 5 and 6.
"""
from collections import Counter, defaultdict
from cells import names


class Classes:
    def __init__(self, code, *, eager=False, trace=None):
        code = tuple(code)
        self.counts = Counter()
        self.trace = trace
        self.eager = eager
        self.parent, self.size, self.child, self.label = [], [], [], []
        self.wait = []
        self.objects = {}
        for x in names(code):
            slot = self.make("T(" + x + ")")
            self.objects[x] = self.make(x, slot)
        for op, x, y in code:
            target = self.target(x)
            if op in ("&", "new"):
                self.join(target, self.objects[y])
            elif op == "=":
                self.copy(target, self.target(y))
            elif op == "read":
                base = self.target(y)
                if self.child[base] is None:
                    self.attach(base, target)
                else:
                    self.copy(target, self.child[base])
            else:
                source = self.target(y)
                if self.child[target] is None:
                    self.attach(target, source)
                else:
                    self.copy(self.child[target], source)
        self.solve_cost = self.counts.copy()
        # One inversion for answering queries. No all-pairs enumeration needed.
        self.members = defaultdict(set)
        for x, loc in self.objects.items():
            self.members[self.find(loc)].add(x)

    def make(self, label, child=None):
        root = len(self.parent)
        self.parent.append(root)
        self.size.append(1)
        self.child.append(child)
        self.label.append(label)
        self.wait.append(None)
        return root

    def find(self, x):
        self.counts["find"] += 1
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def target(self, x):
        return self.find(self.child[self.find(self.objects[x])])

    def copy(self, dest, src):
        """cjoin(dest, src): the SOURCE controls the condition."""
        src, dest = self.find(src), self.find(dest)
        if src == dest:
            return
        if self.child[src] is None and not self.eager:
            self.counts["pending"] += 1
            if self.trace is not None:
                self.trace.append(f"wait on {self.label[src]} for {self.label[dest]}")
            self.wait[src] = self.concat(self.wait[src], dest)
        else:
            self.join(dest, src)

    @staticmethod
    def concat(a, b):
        # A pending tree has integer leaves. Joining two untyped roots is O(1)
        # apart from the union/find operations, even with long pending lists.
        return b if a is None else a if b is None else (a, b)

    def wake(self, r, work):
        stack = [self.wait[r]]
        self.wait[r] = None
        while stack:
            item = stack.pop()
            if isinstance(item, tuple):
                stack.extend(item)
            elif item is not None:
                self.counts["wake"] += 1
                work.append((r, item))

    def attach(self, root, child):
        self.child[root] = child
        work = []
        self.wake(root, work)
        self.drain(work)

    def join(self, left, right):
        self.drain([(left, right)])

    def drain(self, work):
        while work:
            a, b = work.pop()
            a, b = self.find(a), self.find(b)
            if a == b:
                continue
            if self.size[a] < self.size[b]:
                a, b = b, a
            ca, cb = self.child[a], self.child[b]
            if self.trace is not None:
                self.trace.append(f"join {self.label[a]} with {self.label[b]}")
            self.parent[b] = a
            self.size[a] += self.size[b]
            self.counts["union"] += 1
            self.wait[a] = self.concat(self.wait[a], self.wait[b])
            self.wait[b] = None
            if ca is not None and cb is not None:
                # Merge first, then unify the children. Self pointers terminate.
                work.append((ca, cb))
            elif ca is None:
                self.child[a] = cb
            if self.child[a] is not None:
                self.wake(a, work)

    def aliases(self, x, y):
        a, b = self.target(x), self.target(y)
        return a == b and bool(self.members.get(a))

    def expand(self):
        return {x: set(self.members.get(self.target(x), ())) for x in self.objects}
