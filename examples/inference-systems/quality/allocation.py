"""Stop or add one draw. The planner never sees a suffix or an exact answer."""
from collections import defaultdict
from itertools import product
import json
import random
import sys

from tasks import NUM, RESULTS, grade, passes, pick, records

SIZE = 8
BUDGETS = (1, 2, 3, 4, 6, 8)
PRICES = (0., .01, .03, .1)
CUTS = (-100., -4., -2., -1., -.5, 0.)
COST = 5  # four generated digits and a verification. Illustrative serial clock.


def offline(curves, capacity):
    # Each task gets at least one try. Index 0 of a curve is unused.
    if capacity < len(curves):
        raise ValueError("each task needs a first candidate")
    prev = [(0, ())] * (capacity + 1)
    for i, values in enumerate(curves):
        row = [None] * (capacity + 1)
        for b in range(i+1, capacity+1):
            row[b] = max((prev[b-k][0] + values[k], prev[b-k][1] + (k,))
                         for k in range(1, min(len(values)-1, b-i)+1))
        prev = row
    return prev[-1]


def state(n, checked, logp):
    return (min(n, 3), checked, logp >= -2)


def fit(rows):
    # Estimate one-step changes under the actual selection rule on fit data only.
    table = defaultdict(list)
    for x in rows:
        p = x["paths"]
        for n in range(1, NUM):
            c = pick(x, p[:n])
            t = pick(x, p[:n+1])
            s = state(n, passes(x, c), c["logp"])
            table[s].append(int(grade(x, t))-int(grade(x, c)))
    return {k: (sum(v), len(v)) for k, v in table.items()}


def priority(name, param, n, checked, logp, table):
    if n == NUM:
        return None
    if name == "fixed":
        return 0 if n < param else None
    if name == "threshold":
        return None if checked and logp >= param else 0
    assert name == "gain"
    wins, count = table.get(state(n, checked, logp), (0, 0))
    estimate = wins / count if count else 0.
    return estimate if estimate > param else None


def plan(rows, table, name, param, budget):
    # Only reveal a new draw *after* deciding which task to extend.
    assert len(rows) == SIZE and budget >= SIZE
    seen = [[] for _ in rows]
    order, done, live = [], {}, {}
    for slot in range(budget):
        if slot < SIZE:
            i = slot
        elif live:
            i = max(live, key=lambda j: (live[j], -len(seen[j]), -j))
        else:
            break
        order.append(i)
        n = len(seen[i]) + 1
        seen[i].append(rows[i]["paths"][n-1])
        c = pick(rows[i], seen[i])
        value = priority(name, param, n, passes(rows[i], c), c["logp"], table)
        if value is None:
            done[i] = slot+1
            live.pop(i, None)
        else:
            live[i] = value
    done.update({i: len(order) for i in live})
    return order, done


def measure(rows, order, done, deadline=None, fallback=False):
    # At the cutoff we can use only finished, verified draws.
    elapsed = len(order) * COST
    limit = elapsed if deadline is None else min(deadline, elapsed)
    k, partial = divmod(limit, COST)
    n = [order[:k].count(j) for j in range(len(rows))]
    answers, covered, correct = [], 0, 0
    for i, (x, count) in enumerate(zip(rows, n, strict=True)):
        paths = x["paths"][:count]
        covered += any(grade(x, c) for c in paths)
        if count and (fallback or done[i] <= k):
            c = pick(x, paths)
            correct += grade(x, c)
            answers.append(c["answer"])
        else:
            answers.append(None)
    return dict(completed=sum(a is not None for a in answers), correct=correct,
                covered=covered, counts=n, answers=answers, partial=partial, cost=limit)


def groups(rows):
    assert len(rows) % SIZE == 0
    return [rows[j:j+SIZE] for j in range(0, len(rows), SIZE)]


def evaluate(rows, table, name, param, b, **kw):
    batch = []
    for block in groups(rows):
        order, done = plan(block, table, name, b if name=="fixed" else param, b*SIZE)
        batch.append(measure(block, order, done, **kw))
    return batch


def total(blocks, key):
    return sum(x[key] for x in blocks)


def choose(dev, table):
    config = {}
    for name, space in (("threshold", CUTS), ("gain", PRICES)):
        scores = []
        for v in space:
            out = [r for b in BUDGETS for r in evaluate(dev, table, name, v, b)]
            scores.append((total(out, "correct"), -total(out, "cost"), v))
        print(name, scores)
        config[name] = max(scores)[-1]
    return config


def oracle(rows, b):
    # Knows the grade of every path before spending, can select any correct sample.
    curves = [[0]+[int(any(grade(x, c) for c in x["paths"][:n]))
                   for n in range(1, NUM+1)] for x in rows]
    return sum(offline(block, b*SIZE)[0] for block in groups(curves))


def paired(diffs):
    rng = random.Random(48)
    bs = sorted(sum(rng.choices(diffs, k=len(diffs))) for _ in range(10000))
    return sum(diffs), (bs[249], bs[9749])


def audit(test, table, config):
    trace = []
    name = "gain"
    for block in groups(test):
        order, done = plan(block, table, name, config[name], 24)
        trace.append(dict(order=order, done=done, **measure(block, order, done)))
        # Change every unseen prefix suffix independently of current scores.
        for t in range(len(order)+1):
            past = order[:t]
            altered = []
            for i, x in enumerate(block):
                n = past.count(i)
                p = x["paths"]
                altered.append(dict(factors=x["factors"], paths=p[:n]+[dict(
                    answer="0000", logp=0.) for _ in p[n:]]))
            new, _ = plan(altered, table, name, config[name], 24)
            assert new[:t+1] == order[:t+1]
    return trace


def main():
    curves = [[0, 40, 41, 90], [0, 40, 60, 61]]
    assert offline(curves, 4) == (130, (3, 1))
    for c in product((10, 20, 30), repeat=4):
        a, b = [[0, 10, *x] for x in (c[:2], c[2:])]
        for cap in range(2, 7):
            assert offline([a,b], cap)[0] == max(a[i]+b[j] for i,j in
                product(range(1, 4), repeat=2) if i+j<=cap)
    print("offline:", offline(curves, 4), "checked", 81*5)
    table = fit(records("fit"))
    for k in sorted(table):
        print(k, table[k])
    config = choose(records("dev"), table)
    print("selected", config)
    if "--dev" in sys.argv:
        return
    test = records("test")
    trace = audit(test, table, config)
    if "--trace" in sys.argv:
        print(json.dumps(trace, separators=(",", ":")))
        return
    print("lead group", trace[0])
    for b in BUDGETS:
        report = {}
        for name, v in dict(fixed=None, **config).items():
            results = evaluate(test, table, name, v, b)
            report[name] = results
            print(b, name, {k:total(results,k) for k in ("cost","covered","completed","correct")})
        print("oracle", b, oracle(test, b))
        for name in config:
            print(name, "-fixed", paired([x["correct"] - y["correct"]
                for x, y in zip(report[name], report["fixed"], strict=True)]))
    for deadline in (38, 98, 120):
        for name, v in dict(fixed=None, **config).items():
            for fallback in (False, True):
                out = evaluate(test, table, name, v, 3, deadline=deadline, fallback=fallback)
                print("deadline", deadline, name, "fallback", fallback,
                      {k:total(out,k) for k in ("cost","partial","covered","completed","correct")})


if __name__ == "__main__":
    main()
