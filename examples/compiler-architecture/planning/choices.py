"""Finite decision problems with hypothetical additive costs. No timings."""
from heapq import heappop, heappush
from itertools import product
import argparse

# M: matrix product. B: bias. A: activation. D: broadcast. T: combined post.
SCORE = {"M B A": 9, "M T": 8, "M D + A": 11, "Y-only": 5}
RULES = {"post": ("M B A", "M T"), "expand": ("M B A", "M D + A"),
         "recover": ("M D + A", "M B A"), "library": ("M D + A", "Y-only")}


def step(state, action, expose):
    old, new = RULES[action]
    if state == old and not (expose and new == "Y-only"):
        return new
    return state


def pipeline(order, expose=False):
    state = "M B A"
    for action in order:
        state = step(state, action, expose)
    return state


def search(budget, expose=False):
    # Budget counts expanded programs. Score a complete neighbor on discovery.
    best = (SCORE["M B A"], "M B A")
    queue = [best]
    seen = {best[1]}
    expanded = []
    while queue and len(expanded) < budget:
        _, state = heappop(queue)
        expanded.append(state)
        for rule in RULES:
            new = step(state, rule, expose)
            if new not in seen:
                seen.add(new)
                candidate = (SCORE[new], new)
                best = min(best, candidate)
                heappush(queue, candidate)
    return expanded, best


def transfer(src, dst, price):
    if src == dst:
        return 0
    if (src, dst) == ("p", "r"):
        return price
    return float("inf")


def chain(layers, price):
    # Each implementation is a tuple (input format, output format, cost, name).
    current = {"r": (0, ())}
    for layer in layers:
        following = {}
        for needed, result, run, name in layer:
            for have, (cost, path) in current.items():
                new = cost + transfer(have, needed, price) + run
                if new < following.get(result, (float("inf"), ()))[0]:
                    following[result] = (new, path + (name,))
        current = following
    return current


BASE = [[("r", "r", 6, "r"), ("r", "p", 3, "p")],
        [("r", "r", 2, "r"), ("p", "r", 3, "p")]]


def plans(price, expose, fused=True):
    # The user and a reader can share the same row-major copy of the product.
    result = {}
    for (_, src, cost, _), (dst, _, post, _) in product(*BASE):
        if transfer(src, dst, price) == float("inf"):
            continue
        need_copy = src == "p" and (dst == "r" or expose)
        result[src + dst] = cost + post + (price if need_copy else 0)
    if not expose and fused:
        result["Y-only"] = 5
    return result


def fork(price, shared, allow_p=True):
    # First letter is production of H; remaining letters are inputs of P and Q.
    # Both readers return ordinary results. Ignore their common final addition.
    scores = {}
    for src, left, right in product("rp", repeat=3):
        if "p" in (left, right) and src == "r":
            continue
        if not allow_p and left == "p":
            continue
        copies = (left, right).count("r") if src == "p" else 0
        if shared:
            copies = min(1, copies)
        scores[src+left+right] = ({"r": 6, "p": 3}[src] + {"r": 2, "p": 5}[left]
                                  + {"r": 2, "p": 4}[right] + copies * price)
    return scores


def winners(scores):
    return [k for k, v in scores.items() if v == min(scores.values())]


def main(budget, price):
    print("fixed", pipeline(["post", "expand", "library"]), "or",
          pipeline(["expand", "library", "post"]))
    for expose in (False, True):
        print("return", "C,Y" if expose else "Y", "search", search(budget, expose))
        choices = plans(price, expose)
        print("  layouts", choices, "best", winners(choices))
    print("chain, Y without fusion", chain(BASE, price))
    for shared in (False, True):
        scores = fork(price, shared)
        print("shared", shared, scores, "best", winners(scores))
    print("P requires r", fork(price, True, False))
    assert search(2)[1][0] == 8 and search(3)[1][0] == 5 and search(3, True)[1][0] == 8
    for c in range(9):
        assert chain(BASE, c)["r"][0] == min(plans(c, False, False).values())
        assert plans(c, True) == {"rr": 8, "pr": 5+c, "pp": 6+c}
        assert min(fork(c, True).values()) == min(10, 7+c)
    assert winners(fork(2, False)) == ["rrr"] and winners(fork(2, True)) == ["prr"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--budget", type=int, default=3)
    cli.add_argument("--copy", type=int, default=2)
    args = cli.parse_args()
    if min(args.budget, args.copy) < 0 or not __debug__:
        cli.error("use nonnegative inputs and run without -O")
    main(args.budget, args.copy)
