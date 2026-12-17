"""Change one proposal without inventing a new wall clock. CPU, Python 3.10+."""

import argparse
from collections import Counter
from pathlib import Path

from costs import MODELS, count as estimate
from engine.iteration import Engine, Request
from engine.scheduler import Ready, choose, validate, count
from engine.teaching import Teaching
from engine.rows import plan_rows, selected
from engine.pages import descriptor, Table
from observe import reconstruct, records

RESULTS = Path(__file__).parent / "results"


def least_history(ready, *args):
    return choose(sorted(ready, key=lambda r: r.done), *args)


def progress(planner):
    case = {
        "pages": 3,
        "page_size": 2,
        "requests": {n: {"prompt": [1, 2, 3, 4, 5]} for n in "AB"},
    }
    backend = Teaching(case, {"A": [0], "B": [0]}, model=False)
    engine = Engine(backend, 2, 2, "evict", planner)
    for n in "AB":
        engine.accept(Request(n, case["requests"][n]["prompt"], 1))
    # This key suffices only for these deterministic planners and this closed input.
    seen = {}
    for i in range(1, 21):
        step = engine.turn()
        if not step:
            return "stalled", i
        for _, n, _, _ in step["emit"]:
            engine.drop(n)
        state = engine.view()
        print(
            i,
            "evict",
            step["evict"],
            "spans",
            step["spans"],
            "done",
            [(r.name, r.done) for r in state],
            "outputs",
            len(step["emit"]),
        )
        if not state:
            return "finished", i
        if state in seen:
            return "repeat", seen[state], i
        seen[state] = i
    return "inconclusive", 20


def schedule_to_rows():
    for q in (3, 2):
        inputs = {
            "C": dict(past=0, input=[11, 12, 13][:q], score=[2], next=q == 3),
            "A": dict(past=5, input=[24], score=[], next=True),
        }
        plan = plan_rows(["C", "A"], inputs)
        desc = descriptor([Table(q, (0,)), Table(6, (1,))], [q, 1], 16)
        assert plan["score"] == [["C", 2, 1]]
        assert plan["next"] == ({"C": 2, "A": 3} if q == 3 else {"A": 2})
        print(
            "C rows",
            q,
            "descriptor",
            desc,
            "selected",
            selected(plan),
            "next",
            plan["next"],
            "score",
            plan["score"],
        )


def proposals():
    _, cases, t, m = next(records(RESULTS / "tight.txt"))
    reconstruct(cases, t, m)
    done = Counter()
    known = {n: c["length"] for n, c in cases.items()}
    for e in t["turns"][:10]:
        assert not e["exit"]
        for n in e["evict"]:
            done[n] = 0
        for n, h, q in e["spans"]:
            assert done[n] == h
            done[n] += q
        for _, n, _, _ in e["emit"]:
            known[n] += 1
    width = t["width"]
    ready = [
        Ready(n, done[n], known[n], count(done[n], width))
        for n, _, _, i in t["arrivals"]
        if i <= 10
    ]
    free = t["pages"] - sum(r.held for r in ready)
    args = free, t["budget"], width, t["chunk"]
    print("turn 11, free", free, "requests", len(ready))
    assert [r.name for r in ready[6:8]] == ["6", "7"]
    for label, items, policy in [
        ("observed", ready, "evict"),
        ("wait", ready, "wait"),
        ("7 before 6", ready[:6] + [ready[7], ready[6]] + ready[8:], "evict"),
    ]:
        victims, jobs = choose(items, *args, policy)
        validate(ready, *args, victims, jobs)
        if label == "observed":
            e = t["turns"][10]
            assert (
                victims == e["evict"]
                and [[n, done[n], q] for n, q in jobs] == e["spans"]
            )
        print(
            label,
            "evict",
            victims,
            "rows",
            sum(q for _, q in jobs),
            "jobs",
            jobs,
            "eligible",
            [n for n, q in jobs if done[n] + q == known[n]],
        )


def totals(file):
    name, cases, t, m = next(records(RESULTS / file))
    data = reconstruct(cases, t, m)

    def triangle(h):
        return h * (h + 1) // 2

    done = Counter()
    pairs = extra = 0
    work = Counter()
    assert not m["audit"]
    for step in t["turns"]:
        # Ordinary generation only: one projection per distinct next-token row.
        assert not step["score"] and len(step["take"]) == len(step["emit"])
        parts = [(h, q) for _, h, q in step["spans"]]
        work.update(estimate(MODELS["q3"], parts, len(step["take"]), t["width"]))
        for n in step["evict"]:
            extra += triangle(done.pop(n))
        for n, h, q in step["spans"]:
            assert done[n] == h
            pairs += q * h + triangle(q)
            done[n] += q
    assert all(done[n] == c["length"] + c["limit"] - 1 for n, c in cases.items())
    base = sum(triangle(v) for v in done.values())
    assert work["rows"] == data["rows"]
    assert work["pairs"] == pairs == base + extra
    assert work["projected"] == sum(len(x) for x in data["outputs"].values())
    print(
        name,
        t["pages"],
        "rows",
        data["rows"] - data["lost"],
        "+",
        data["lost"],
        "visible pairs/head/layer",
        base,
        "+",
        extra,
    )
    keys = ("linear_flops", "attention_flops", "head_flops")
    print("projected", work["projected"], "rows", {k: work[k] for k in keys})
    print("effective matrix TFLOPs", sum(work[k] for k in keys) / 1e12)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["rows", "progress", "turn", "pairs"])
    a = p.parse_args()
    if a.case == "rows":
        schedule_to_rows()
    elif a.case == "progress":
        for f in (choose, least_history):
            print(f.__name__, progress(f))
    elif a.case == "turn":
        proposals()
    else:
        for file in ("high.txt", "tight.txt"):
            totals(file)
