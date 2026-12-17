"""Read completed GPU runs without the model, page manager or scheduling policy."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path


def records(file):
    with file.open(encoding="utf8") as src:
        first = json.loads(next(src))
        if "requests" in first:
            yield file.stem, first["requests"], first["trace"], first["model"]
            return
        for line in src:
            data = json.loads(line)
            cases = {
                str(i): dict(at=at, length=p, limit=g)
                for i, (at, p, g) in enumerate(data["jobs"])
            }
            yield data["name"], cases, data["trace"], first


def reconstruct(cases, trace, model):
    """Rebuild a synchronous, exclusive-page run. Independent of the scheduler.

    With --audit compare the actual device inputs and writes. Logits and pages
    themselves are not stored. Model correctness needs a separate forward.
    """
    step = 0

    def check(ok, reason):
        if not ok:
            raise ValueError(f"turn {step}: {reason}")

    def real(v):
        return type(v) in (int, float) and math.isfinite(v)

    def log_probability(v):
        return real(v) and v <= 1e-6

    width, cap = trace["width"], trace["pages"]
    p = {n: c.get("length") or len(c["ids"]) for n, c in cases.items()}
    rejected = {n for n, c in cases.items() if p[n] + c["limit"] - 1 > cap * width}
    check(sorted(rejected) == sorted(trace["rejected"]), "rejections")
    req = set(cases) - rejected
    arrivals = trace["arrivals"]
    check(sorted(a[0] for a in arrivals) == sorted(cases), "arrivals")
    start = {n: sent for n, sent, _, _ in arrivals}
    for n, sent, accepted, k in arrivals:
        check(0 <= k <= len(trace["turns"]), "arrival boundary")
        if k == len(trace["turns"]):
            finish = trace["turns"][-1]["end"] if k else 0
            check(
                n in rejected
                and cases[n]["at"] <= sent <= accepted
                and accepted >= finish,
                "late rejection",
            )
    active, table = {}, {}
    outputs = {n: [] for n in start if n in req}
    received = {n: [] for n in outputs}
    scored = set()
    visible = set()
    history = []
    evictions = rows = lost = 0
    previous = 0
    for step, event in enumerate(trace["turns"], 1):
        begin, end = event["start"], event["end"]
        check(previous <= begin <= event["computed"] <= end, "clock")
        for n, sent, accepted, k in arrivals:
            if k != step - 1:
                continue
            check(
                cases[n]["at"] <= sent <= accepted <= begin and previous <= accepted,
                "arrival time",
            )
            if n in req:
                active[n] = 0
        previous = end
        for name in event["evict"]:
            check(name in table, "cannot evict")
            lost += active[name]
            evictions += 1
            active[name] = 0
            del table[name]
        now = event["tables"]
        frames = [i for v in now.values() for i in v]
        check(
            len(set(frames)) == len(frames)
            and all(type(i) is int and 0 <= i < cap for i in frames),
            "page collision",
        )
        old = table
        table = dict(now)
        spans = event["spans"]
        names = [n for n, _, _ in spans]
        check(
            names
            and len(names) == len(set(names))
            and not set(names).intersection(event["evict"]),
            "batch membership",
        )
        ordinal, targets, ids, pos, pages, offsets = [], [], [], [], [], []
        qo, kv, indices, last = [0], [0], [], []
        for name, h, q in spans:
            bound = p[name] + len(outputs[name])
            check(
                active.get(name) == h
                and type(q) is int
                and 0 < q <= trace["chunk"]
                and h + q <= bound,
                "illegal span",
            )
            active[name] = h + q
            if model["audit"]:
                ids.extend((cases[name]["ids"] + outputs[name])[h : h + q])
                pos.extend(range(h, h + q))
                for i in range(h, h + q):
                    pages.append(now[name][i // width])
                    offsets.append(i % width)
                indices.extend(now[name])
                kv.append(len(indices))
                last.append((h + q - 1) % width + 1)
            for t in cases[name].get("score", []):
                if (name, t) not in scored and h <= t - 1 < h + q:
                    targets.append([qo[-1] + t - 1 - h, name, t])
                    scored.add((name, t))
            qo.append(qo[-1] + q)
            if h + q == bound:
                ordinal.append([qo[-1] - 1, name, len(outputs[name]) + 1])
        check(qo[-1] <= trace["budget"], "row budget")
        rows += qo[-1]
        check(set(now) == {n for n, h in active.items() if h}, "page owners")
        for n, v in now.items():
            base = old.get(n, [])
            check(
                len(v) == (active[n] + width - 1) // width and v[: len(base)] == base,
                "old history or page count",
            )
        emit = event["emit"]
        check([x[:3] for x in emit] == ordinal, "output source or sequence")
        check(
            [x[:3] for x in event["score"]] == targets
            and all(log_probability(x[-1]) for x in event["score"]),
            "score source",
        )
        check(sorted({x[0] for x in ordinal + targets}) == event["take"], "projection")
        if model["audit"]:
            launch = event["evidence"]["launch"]
            check(
                launch
                == dict(
                    ids=ids,
                    positions=pos,
                    writes=[pages, offsets],
                    layout=[qo, kv, indices, last],
                ),
                "device indices",
            )
            comps = event["evidence"]["compare"]
            check(
                [[c["name"], c["start"], c["end"] - c["start"]] for c in comps]
                == spans,
                "reference spans",
            )
            winners = {}
            for c in comps:
                check(
                    len(c["kv_by_layer"]) == 28
                    and len(c["tv"]) == c["end"] - c["start"]
                    and all(real(v) and 0 <= v <= 1 + 1e-6 for v in c["tv"])
                    and all(real(v) and v >= 0 for v in c["kv_by_layer"]),
                    "numerical record",
                )
                check(
                    [pos for pos, _ in c["reference_scores"]]
                    == [pos for _, n, pos in targets if n == c["name"]]
                    and all(log_probability(v) for _, v in c["reference_scores"]),
                    "reference scores",
                )
                # Audit uses exhaustive greediest-ID comparisons on ALL input rows.
                # A recorded BF16 divergence is legal. It tells us the actual winner.
                last = c["end"] - 1
                winner = c["reference_last"]
                check(type(winner) is int and winner >= 0, "last reference")
                seen = set()
                for pos, actual, expected, gap, loss in c["mismatches"]:
                    check(
                        type(pos) is int
                        and c["start"] <= pos <= last
                        and pos not in seen
                        and actual != expected
                        and all(type(x) is int and x >= 0 for x in (actual, expected))
                        and all(real(x) and x >= 0 for x in (gap, loss)),
                        "argmax mismatch",
                    )
                    seen.add(pos)
                    if pos == last:
                        check(expected == winner, "reference winner")
                        winner = actual
                winners[c["name"]] = winner
            check(
                all(token == winners[n] for _, n, _, token in emit),
                "emitted token vs audited argmax",
            )

        stops, cancels = set(), dict(event["cancel"])
        check(len(cancels) == len(event["cancel"]), "duplicate cancellation")
        clock = event["computed"]
        for (_, name, j, token), (to, k, at, piece) in zip(
            emit, event["delivered"], strict=True
        ):
            check(
                (name, j) == (to, k)
                and clock <= at <= end
                and type(token) is int
                and token >= 0,
                "delivery",
            )
            outputs[name].append(token)
            received[name].append(at)
            clock = at
            reason = (
                "eos"
                if token in trace["stop_ids"]
                else "limit"
                if j == cases[name]["limit"]
                else None
            )
            if piece:
                visible.add(name)
            if (
                not reason
                and j >= cases[name].get("cancel_after", math.inf)
                and name in visible
            ):
                reason = "cancel"
                check(name in cancels, "missing cancellation")
                clock = cancels.pop(name)
                check(at <= clock, "cancellation")
            if reason:
                check(name in event["exit"], "missing exit")
                why, ack = event["exit"][name]
                check(reason == why and clock <= ack <= end, "release")
                clock = ack
                stops.add(name)
                del active[name], table[name]
        check(set(event["exit"]) == stops and not cancels, "unexpected stop")
        check(cap - sum(map(len, table.values())) == event["free"], "release count")
        history.append(
            (begin, end, len(active) + len(stops), len(names), len(frames), qo[-1])
        )
    check(not active and not table and all(received.values()), "unfinished requests")
    check(
        rows - lost == sum(p[n] + len(v) - 1 for n, v in outputs.items()),
        "input accounting",
    )
    return dict(
        history=history,
        received=received,
        outputs=outputs,
        start=start,
        rows=rows,
        lost=lost,
        evictions=evictions,
    )


def describe(data):
    h = data["history"]
    times = data["received"]
    if not h:
        return dict(turns=0, outputs=0, rejected=len(data["start"]))
    gap = max((b - a for v in times.values() for a, b in pairwise(v)), default=None)

    return dict(
        turns=len(h),
        rows=data["rows"],
        again=data["lost"],
        evictions=data["evictions"],
        active=max(x[2] for x in h),
        batch=max(x[3] for x in h),
        peak_pages=max(x[4] for x in h),
        outputs=sum(map(len, times.values())),
        ms=round(h[-1][1], 2),
        first_ms=round(max(v[0] - data["start"][n] for n, v in times.items()), 2),
        gap_ms=round(gap, 2) if gap is not None else None,
    )


def streams(data):
    for name, sent in data["start"].items():
        times = data["received"].get(name)
        if not times:
            print(name, "rejected")
            continue
        gap, j = max(
            ((b - a, k) for k, (a, b) in enumerate(pairwise(times), 2)),
            default=(0, None),
        )
        print(
            name,
            dict(
                first_ms=round(times[0] - sent, 3),
                gap_ms=round(gap, 3) if j else None,
                gap_ends_at=j,
                outputs=len(times),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--turn", type=int, help="inspect one turn, numbered from 1")
    p.add_argument(
        "--streams",
        action="store_true",
        help="first output and worst gap for each request",
    )
    a = p.parse_args()
    for file in a.files:
        for name, cases, trace, model in records(file):
            data = reconstruct(cases, trace, model)
            print(name, trace["chunk"], describe(data))
            if a.streams:
                streams(data)
            if a.turn is not None:
                if not 1 <= a.turn <= len(trace["turns"]):
                    p.error(f"{file}: no turn {a.turn}")
                print(
                    json.dumps(trace["turns"][a.turn - 1], ensure_ascii=False, indent=2)
                )
