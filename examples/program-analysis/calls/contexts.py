"""Identity through two callers, and through a chain of forwarders."""
from collections import defaultdict, deque


def paths(matched=True):
    """Record one shortest path to each state of the recursion-free example."""
    def edges(node, origin, stack):
        if node in ("A", "B"):
            yield "in", int(node == "B"), stack+(node,) if matched else ()
        elif node == "in":
            yield "out", origin, stack
        elif node == "out":
            for site in stack[-1:] if matched else ("A", "B"):
                yield "after"+site, origin, stack[:-1]
        elif node == "afterA":
            yield "B", None, ()
    start = ("A", None, ())
    found, work = {start: ("A",)}, deque([start])
    while work:
        item = work.popleft()
        for nxt in edges(*item):
            if nxt not in found:
                found[nxt] = found[item] + (nxt[0],)
                work.append(nxt)
    return found


def suffix(stack, k):
    return stack[-k:] if k else ()


def forwarders(depth, k=None):
    """A and B each enter depth wrappers then id. A passes 0, B passes 1.

    Entry nodes are (number of wrappers remaining, context). k=None uses
    the abstract input as a memo key. Call continuations retain caller keys.
    """
    if type(depth) is not int or depth < 0 or (k is not None and (type(k) is not int or k < 0)):
        raise ValueError("expected nonnegative depths")
    calls = defaultdict(set)
    inputs = defaultdict(set)
    outputs = defaultdict(set)
    todo = deque()

    def call(caller, site, ctx, n, x):
        key = n, (x if k is None else suffix(ctx+(site,), k))
        calls[key].add(caller)
        if x not in inputs[key]:
            inputs[key].add(x)
            todo.append((key, x))

    for i, label in enumerate(("A", "B")):
        call(label, label, (), depth, i)
    while todo:
        key, x = todo.popleft()
        n, ctx = key
        if n:
            call(key, "C"+str(n), () if k is None else ctx, n-1, x)
        else:
            outputs[key].add(x)
    # The example is acyclic. Propagate back in order from id to outer calls.
    for key in sorted(inputs, key=lambda pair: pair[0]):
        for caller in calls[key]:
            outputs[caller] |= outputs[key]
    return inputs, {site: outputs[site] for site in ("A", "B")}


def recursive(k=None):
    """R(x) = x or (R(x)+2) % 8. One recursive site C. No depth bound."""
    if k is not None and (type(k) is not int or k < 0):
        raise ValueError("expected a nonnegative suffix length")
    direct, subscribers = defaultdict(set), defaultdict(set)
    todo = deque()

    def call(parent, ctx, site, x):
        key = x if k is None else suffix(ctx+(site,), k)
        subscribers[key].add(parent)
        if x not in direct[key]:
            direct[key].add(x)
            todo.append((key, x))

    for x, site in enumerate(("A", "B")):
        call(site, (), site, x)
    while todo:
        ctx, x = todo.popleft()
        call(ctx, ctx, "C", x)

    # All possible calls are now known: arguments do not depend on returns.
    # Each parent R adds 2; the outermost callers A and B do not.
    out = defaultdict(set)
    todo.extend((key, x) for key, inputs in direct.items() for x in inputs)
    while todo:
        key, y = todo.popleft()
        if y in out[key]:
            continue
        out[key].add(y)
        for parent in subscribers[key]:
            todo.append((parent, y if parent in ("A", "B") else (y+2) % 8))
    return direct, {site: out[site] for site in ("A", "B")}


if __name__ == "__main__":
    for matched in (False, True):
        seen = paths(matched)
        for site in ("A", "B"):
            values = sorted(value for node, value, _ in seen if node == "after"+site)
            print("stack" if matched else "plain", site, values)
        for witness in (("afterB", 0, ()), ("in", 1, ("B",))):
            if witness in seen:
                print(witness, *seen[witness])
    for k in (0, 1, 2, None):
        entries, answers = forwarders(1, k)
        print(k, "id", [(ctx, sorted(v)) for (n, ctx), v in entries.items() if n == 0],
              "A", sorted(answers["A"]), "B", sorted(answers["B"]))

    for k in (1, 2, 5, None):
        entries, answers = recursive(k)
        print("recursive", k, len(entries), "keys", "A", sorted(answers["A"]), "B", sorted(answers["B"]))
