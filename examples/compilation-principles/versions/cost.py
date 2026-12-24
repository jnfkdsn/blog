"""Source-level counts and an explicit, serial specialization policy."""

from dataclasses import dataclass


def counts(n, k, pair):
    if type(n) is not int or type(k) is not int or n <= 0 or not 0 <= k <= n:
        raise ValueError("need n>0 and 0<=k<=n")
    additions = 2 * n - k
    reads = 2 * additions + k
    writes = 2 * n if pair else n + k
    return additions, reads, writes


def first_gain(prepare, base, special, guard):
    if any(type(t) is not int or t < 0 for t in (prepare, base, special, guard)):
        raise ValueError("use nonnegative integer time units")
    gain = base - special - guard
    return None if gain <= 0 else prepare // gain + 1


@dataclass(frozen=True)
class Costs:
    base: int = 10
    special: int = 4
    guard: int = 1
    prepare: int = 8


def replay(requests, capacity=1, policy="compile", cost=Costs()):
    """A/B/C are keys. '-' always uses the baseline. Evict least recently used."""
    if type(capacity) is not int or capacity < 0 or policy not in ("compile", "pin", "base"):
        raise ValueError("bad policy")
    cache = []
    total = 0
    for key in requests:
        if key not in ("A", "B", "C", "-"):
            raise ValueError("unknown request")
        step = cost.guard if policy != "base" else 0
        if key == "-" or not capacity or policy == "base":
            op = "base"
            step += cost.base
        elif key in cache:
            cache.remove(key)
            cache.append(key)
            op = "hit"
            step += cost.special
        elif len(cache) == capacity and policy == "pin":
            op = "base"
            step += cost.base
        else:
            if len(cache) == capacity:
                cache.pop(0)
            cache.append(key)
            op = "build"
            step += cost.prepare + cost.special
        total += step
        yield key, op, tuple(cache), step, total


if __name__ == "__main__":
    for pair in (False, True):
        for k in (0, 7, 17):
            a, r, w = counts(17, k, pair)
            print("pair", pair, "k", k, "add", a, "read", r, "write", w, "total", r + w)
    print("first strict gain", first_gain(8, 10, 4, 1))
    for seq in ("AABB", "ABAB", "AA---", "AA----"):
        for policy in ("base", "compile", "pin"):
            trace = list(replay(seq, policy=policy))
            print(seq, policy, [r[1] for r in trace], trace[-1][-1])
