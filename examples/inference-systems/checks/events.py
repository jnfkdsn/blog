"""Read only the event log and original request settings, never the engine state."""


def inspect(case, record):
    events = record["events"]
    if any(e[1] not in case["requests"] for e in events) or any(
        a[0] > b[0] for a, b in zip(events, events[1:])
    ):
        raise ValueError("unknown recipient or unsorted time")
    if len(record["turns"]) != len(case["rounds"]):
        raise ValueError("missing turn")
    # This fixture cancels one request *during* an in-flight step.
    cancellations = [(t, n) for t, n, k, *_ in events if k == "cancel"]
    cancel = case["cancel"]
    wanted = [(cancel["time"], cancel["name"])] if record["mode"] == "cancel" else []
    if cancellations != wanted:
        raise ValueError("cancel not seen")
    discard = []
    for slot, turn in zip(case["rounds"], record["turns"]):
        names = [
            n for n in slot["order"] if not any(t <= slot["start"] and n == r for t, r in wanted)
        ]
        if (
            list(dict.fromkeys(row[0] for row in turn["plan"]["rows"])) != names
            or set(turn["plan"]["next"]) != set(names)
            or turn["start"] != slot["start"]
            or turn["end"] != slot["end"]
        ):
            raise ValueError("wrong participants after cancellation")
        for t, r in wanted:
            if slot["start"] < t <= slot["end"] and r in names:
                discard.append([slot["end"], r, "discard", turn["plan"]["next"][r]])
    if [e for e in events if e[2] == "discard"] != discard:
        raise ValueError("in-flight work unaccounted for")
    summary = {}
    for name, cfg in case["requests"].items():
        selected, sent, received, times = [], [], [], []
        cancel, released, pending, scored = None, None, [], []
        for t, r, kind, *args in record["events"]:
            if name != r:
                continue
            if kind == "receive":
                first, ids = args
                if not pending or first != len(received) + 1 or pending.pop(0) != (t, first, ids):
                    raise ValueError("delivery without matching send")
                received.extend(ids)
                times.append(t)
                continue
            if released is not None:
                raise ValueError("event after release")
            if kind == "commit":
                number, token, computed = args
                if (
                    cancel is not None
                    or number != len(selected) + 1
                    or computed != len(cfg["prompt"]) + len(selected)
                ):
                    raise ValueError("invalid commit")
                selected.append(token)
            elif kind == "score":
                scored.append(args[0])
            elif kind == "send":
                first, ids = args
                if (
                    cancel is not None
                    or not ids
                    or first != len(sent) + 1
                    or ids != selected[first - 1 : first - 1 + len(ids)]
                ):
                    raise ValueError("wrong send")
                pending.append((t + case["delivery_delay"], first, ids))
                sent.extend(ids)
            elif kind == "cancel":
                if args != [selected[len(sent) :]] or cancel is not None:
                    raise ValueError("unaccounted pending results")
                cancel = t
            elif kind == "discard":
                if cancel is None:
                    raise ValueError("discard without cancellation")
            elif kind == "release":
                released = t
                if t != max(s["end"] for s in record["turns"] if name in s["plan"]["next"]):
                    raise ValueError("release does not match last use")
                if args != ["cancel" if cancel is not None else "length"]:
                    raise ValueError("wrong reason")
            else:
                raise ValueError(kind)
        if (
            not times
            or pending
            or received != sent
            or scored != cfg["score"]
            or released is None
            or (cancel is None and (received != selected or len(selected) != cfg["limit"]))
        ):
            raise ValueError(f"incomplete stream {name}")
        summary[name] = dict(
            committed=selected,
            received=received,
            times=times,
            first_ms=times[0] - cfg["arrival"],
            chunk_gaps_ms=[b - a for a, b in zip(times, times[1:])],
            cancel=cancel,
            release=released,
        )
    return summary
