"""Check a synchronous teaching trace using only request settings and recorded events.

The schedule consumes each prompt in full, then one committed token per active turn.
It supports cancellation during a turn. No model scores are recomputed here.
"""

from math import isfinite

from .contract import validate


def check_execution(case, record):
    """Reconstruct the next input independently of the recorded plan."""
    requests, events = case["requests"], record["events"]
    if len(record["turns"]) != len(case["rounds"]):
        raise ValueError("missing turn")
    commits = {}
    scores = []
    for t, name, kind, *args in events:
        if kind == "commit":
            if (
                (t, name) in commits
                or len(args) != 3
                or any(type(x) is not int or x < 0 for x in args)
            ):
                raise ValueError("duplicate or malformed commit")
            commits[t, name] = args
        elif kind == "score":
            target, logp = args
            if (
                type(target) is not int
                or type(logp) not in (int, float)
                or not isfinite(logp)
                or logp > 0
            ):
                raise ValueError("expected a position and a finite nonpositive log probability")
            scores.append((t, name, target))

    cancel = case["cancel"]
    wanted = [(cancel["time"], cancel["name"])] if record["mode"] == "cancel" else []
    if [(t, n) for t, n, k, *_ in events if k == "cancel"] != wanted:
        raise ValueError("wrong cancellation")
    known = {n: cfg["prompt"].copy() for n, cfg in requests.items()}
    computed = dict.fromkeys(requests, 0)
    closed = set()
    expected_scores, discards = [], []
    previous_end = None
    for slot, turn in zip(case["rounds"], record["turns"]):
        start, end = slot["start"], slot["end"]
        if (
            (turn["start"], turn["end"]) != (start, end)
            or start >= end
            or (previous_end is not None and start < previous_end)
        ):
            raise ValueError("wrong or overlapping synchronous turns")
        previous_end = end
        order = [n for n in slot["order"] if n not in closed]
        segments = {}
        for n in order:
            if requests[n]["arrival"] > start:
                raise ValueError(f"{n} scheduled before arrival")
            h = computed[n]
            segments[n] = dict(
                past=h, input=known[n][h:], next=True, score=requests[n]["score"] if h == 0 else []
            )
        # Derive a fresh (request, position) -> row map, including score targets.
        plan = turn["plan"]
        validate(dict(order=order, requests=segments), plan)
        for n in order:
            if any(n == victim and start < t <= end for t, victim in wanted):
                discards.append([end, n, "discard", plan["next"][n]])
                closed.add(n)
                continue
            expected_scores.extend((end, n, target) for target in segments[n]["score"])
            if (end, n) not in commits:
                raise ValueError(f"{n} requires a commit at turn completion {end}")
            number, token, length = commits.pop((end, n))
            prompt_len = len(requests[n]["prompt"])
            if length != len(known[n]) or number != length - prompt_len + 1:
                raise ValueError(f"{n} inconsistent progress at {end}")
            computed[n] = length
            known[n].append(token)
            if number == requests[n]["limit"]:
                closed.add(n)
    if commits or sorted(scores) != sorted(expected_scores):
        raise ValueError("unmatched commits or prompt scores")
    if [e for e in events if e[2] == "discard"] != discards or len(discards) != len(wanted):
        raise ValueError("in-flight work unaccounted for")


def check_delivery(case, record, name):
    """Check one request's output sequence separately from its input rows."""
    cfg = case["requests"][name]
    selected, sent, received, times, pending = [], [], [], [], []
    cancel = released = send_due = None
    last_use = max(turn["end"] for turn in record["turns"] if name in turn["plan"]["next"])
    for t, r, kind, *args in record["events"]:
        if name != r:
            continue
        if send_due is not None and (kind != "send" or t != send_due):
            raise ValueError("missing send at the prescribed flush time")
        if kind in ("send", "receive"):
            first, ids = args
            if (
                type(first) is not int
                or not isinstance(ids, list)
                or any(type(token) is not int or token < 0 for token in ids)
            ):
                raise ValueError("expected integer sequence number and token IDs")
        if kind == "receive":
            # A message already sent may arrive after the cache has been released.
            if not pending or first != len(received) + 1 or pending.pop(0) != (t, first, ids):
                raise ValueError("delivery without matching send")
            received.extend(ids)
            times.append(t)
            continue
        if released is not None:
            raise ValueError("event after release")
        if kind == "commit":
            number, token, _ = args
            if cancel is not None or number != len(selected) + 1:
                raise ValueError("invalid commit")
            selected.append(token)
            # Only the second output may be buffered under this fixture's merge rule.
            if record["mode"] == "single" or number != 2 or number == cfg["limit"]:
                send_due = t
        elif kind == "send":
            if (
                send_due is None
                or cancel is not None
                or not ids
                or first != len(sent) + 1
                or ids != selected[len(sent) :]
            ):
                raise ValueError("wrong send")
            pending.append((t + case["delivery_delay"], first, ids))
            sent.extend(ids)
            send_due = None
        elif kind == "cancel":
            if args != [selected[len(sent) :]] or cancel is not None:
                raise ValueError("unaccounted pending results")
            cancel = t
        elif kind == "discard":
            if cancel is None:
                raise ValueError("discard without cancellation")
        elif kind == "release":
            released = t
            if t != last_use or args != ["cancel" if cancel is not None else "length"]:
                raise ValueError("wrong last use or release reason")
        elif kind != "score":
            raise ValueError(kind)
    if (
        not times
        or pending
        or received != sent
        or released is None
        or (cancel is None and (received != selected or len(selected) != cfg["limit"]))
    ):
        raise ValueError(f"incomplete stream {name}")
    return dict(
        committed=selected,
        received=received,
        times=times,
        first_ms=times[0] - cfg["arrival"],
        chunk_gaps_ms=[b - a for a, b in zip(times, times[1:])],
        cancel=cancel,
        release=released,
    )


def inspect(case, record):
    events = record["events"]
    if record["mode"] not in ("single", "merge", "cancel"):
        raise ValueError("unknown mode")
    if any(
        e[1] not in case["requests"]
        or type(e[0]) is not int
        or e[0] < case["requests"][e[1]]["arrival"]
        for e in events
    ):
        raise ValueError("unknown request or event before arrival")
    if any(a[0] > b[0] for a, b in zip(events, events[1:])):
        raise ValueError("unsorted time")
    check_execution(case, record)
    return {n: check_delivery(case, record, n) for n in case["requests"]}
