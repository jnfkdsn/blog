"""One pointer field per object. Compare an allocation-site heap to a recency heap."""
from dataclasses import dataclass, field


@dataclass
class Heap:
    recent: bool
    env: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)

    def allocate(self, var, site):
        # All live references to the previous recent object must age together.
        old, last = site + "*", site + "!"
        if self.recent and last in self.fields:
            def rename(xs):
                return {old if v == last else v for v in xs}
            self.env = {v: rename(xs) for v, xs in self.env.items()}
            self.fields = {v: rename(xs) for v, xs in self.fields.items()}
            self.fields.setdefault(old, set()).update(self.fields.pop(last))
        loc = last if self.recent else old
        self.fields.setdefault(loc, set()).add("null")
        self.env[var] = {loc}

    def put(self, var, targets):
        targets = set(targets)
        locs = self.env[var]
        if not locs or not locs <= self.fields.keys():
            raise ValueError("only known, live heap objects can be written")
        for loc in locs:
            if len(locs) == 1 and loc.endswith("!"):
                self.fields[loc] = set(targets)
            else:
                self.fields[loc].update(targets)

    def get(self, var):
        return set().union(*(self.fields[o] for o in self.env[var]))


def snapshots(recent):
    h = Heap(recent)
    # Local names a and b denote addresses in two other stable objects.
    h.allocate("p", "S")
    h.put("p", {"a"})
    h.env["q"] = h.env["p"].copy()
    h.allocate("p", "S")
    h.put("p", {"b"})
    return h


def reachable(fields, roots):
    """Objects reachable from the external roots, including through fields."""
    seen, todo = set(), list(roots)
    while todo:
        x = todo.pop()
        if x in seen or x not in fields:
            continue
        seen.add(x)
        todo.extend(fields[x])
    return seen
