"""Read the communication records with Python alone. Keep assertions enabled."""

import argparse
import json
from pathlib import Path
from statistics import median

if __package__:
    from .paths import estimate, traffic
else:
    from paths import estimate, traffic

HERE = Path(__file__).resolve().parent
SAVED = HERE / "results"


def blocks(data):
    counts = [rank["exchange"]["send"] for rank in data]
    assert counts == [[1, 2, 0, 0], [0, 1, 3, 0], [0, 0, 0, 0], [1, 0, 1, 0]]
    for d, rank in enumerate(data):
        assert [case["n"] for case in rank["ring"]] == [8, 10, 1]
        x = rank["exchange"]
        assert x["receive"] == [c[d] for c in counts]
        assert x["rows"] == [
            [s, d, j] for s, c in enumerate(counts) for j in range(c[d])
        ]
        print("rank", d, "counts", counts[d], "received", x["rows"])
    for i in range(len(data[0]["ring"])):
        group = [x["ring"][i] for x in data]
        n = group[0]["n"]
        p = len(group)
        width = (n + p - 1) // p

        def block(k, owners):
            return [
                sum(group[r]["input"][j] for r in owners) if j < n else 0
                for j in range(k * width, (k + 1) * width)
            ]

        walk = []
        for r, case in enumerate(group):
            assert case["input"] == [(j + 1) * 5**r for j in range(n)]
            assert len(case["steps"]) == case["calls"] == 2 * (p - 1)
            assert case["sent"] == 8 * width * case["calls"]
            assert (
                case["output"]
                == case["native"]
                == [sum(c["input"][j] for c in group) for j in range(n)]
            )
            for t, e in enumerate(case["steps"]):
                prev = group[(r - 1) % p]["steps"][t]
                phase, hop = divmod(t, p - 1)
                assert (e["phase"], e["hop"]) == (("sum", "copy")[phase], hop)
                k = e["dst"]
                assert k == prev["src"] == (r - 2 + phase - hop) % p
                assert e["incoming"] == prev["outgoing"]
                owners = (
                    [(k + j + 1) % p for j in range(hop + 1)]
                    if phase == 0
                    else list(range(p))
                )
                assert e["incoming"] == block(k, owners)
                assert e["after"] == block(k, owners + [r] if phase == 0 else owners)
                if i == 0 and k == 0:
                    walk.append((t + 1, r, e["incoming"], e["after"]))
        for step, rank, incoming, after in sorted(walk):
            print("block 0", step, "at", rank, incoming, "=>", after)
        print("n, payload per rank", n, group[0]["sent"])


def rows(data):
    # An independent schedule for this fixed exercise. A leaves after step 0.
    # B advances from position 6, C joins at step 1 at position 0.
    start = {"A": 32, "B": 6, "C": 0}
    base = {"A": 100, "B": 200, "C": 300}
    slots = {"A": (2, 3), "B": (4, 8), "C": (9, 0)}
    active = ("AB", "BC", "BC")
    modes = ("local", "correct", "both")
    assert len(data) == 2 and all(len(log) == len(active) * len(modes) for log in data)
    for step, batch in enumerate(active):
        plan = [f"{k}:{start[k]}" for k in batch]
        units = [base[k] + start[k] for k in batch]
        expected = [11 * value for value in units]
        for index, mode in enumerate(modes):
            seq = step * len(modes) + index
            # Indices into the plan, in physical row order. Only the middle
            # batch sorts by local slot, reversing rank 1 alone (C=0, B=8).
            orders = []
            parts = []
            for rank, scale in enumerate((1, 10)):
                reverse = mode == "both" or (step, mode, rank) == (1, "local", 1)
                order = [1, 0] if reverse else [0, 1]
                orders.append(order)
                parts.append([scale * units[j] for j in order])
            reduced = [x + y for x, y in zip(*parts, strict=True)]
            for rank, order in enumerate(orders):
                want = dict(
                    step=step,
                    group_seq=seq,
                    mode=mode,
                    plan=plan,
                    rows=[plan[j] for j in order],
                    slots=[slots[batch[j]][rank] for j in order],
                    part=parts[rank],
                    reduced=reduced,
                    expected=expected,
                    restored=[reduced[order.index(j)] for j in range(len(batch))],
                )
                item = data[rank][seq]
                for key, value in want.items():
                    assert item[key] == value, (rank, seq, key, item[key], value)
                assert (want["restored"] == expected) == (seq != 3)
            print(
                seq,
                data[0][seq]["rows"],
                data[1][seq]["rows"],
                reduced,
                "expected in plan order",
                expected,
            )
        # Three orderings are three trials of one batch, not three decode steps.
        for k in batch:
            start[k] += 1


def wait(data):
    assert set(data) == {"slow", "cycle", "leave", "restart"}
    for case, pair in data.items():
        expected = {"cycle": ["error", "error"], "leave": ["error", "left"]}
        assert [log[-1]["data"] for log in pair] == expected.get(case, ["complete"] * 2)
        for r, log in enumerate(pair):
            assert all(a["us"] <= b["us"] for a, b in zip(log, log[1:]))
            order = "BA" if case == "cycle" and r == 1 else "AB"
            assert log[0]["groups"] == order and log[-1]["event"] == "result"
            status = log[-1]["data"]
            print(case, r, order, status)
            events = ["plan"]
            if r == 1 and case == "slow":
                events.append("delay")
            if r == 1 and case == "leave":
                events.append("leaving")
            if status == "complete":
                events.extend(["enter", "done", "enter", "done"])
            elif status == "error":
                events.extend(["enter", "backend_error"])
            names = [e["event"] for e in log]
            assert names == events + ["result"], (case, r, "events", names)
            if "delay" in events:
                assert log[1].get("ms") == 350, (case, r, "delay", log[1])
            calls = [e for e in log if e["event"] in ("enter", "done", "backend_error")]
            count = len(calls) // 2
            for i in range(count):
                start, end = calls[2 * i : 2 * i + 2]
                assert start["event"] == "enter" and start["local"] == i
                assert start["group"] == end["group"] == order[i]
                assert start["group_seq"] == 0 and start["op"] == "SUM"
                assert start["input"] == {"A": 1, "B": 10}[order[i]] + r
                if status == "complete":
                    assert (
                        end["event"] == "done"
                        and end["output"] == {"A": 3, "B": 21}[order[i]]
                    )
                else:
                    assert end["event"] == "backend_error" and end.get("symptom")
                print(
                    " ",
                    order[i],
                    end.get("symptom", end.get("output")),
                    (end["us"] - start["us"]) / 1000,
                    "ms between log entries",
                )


def qwen(result):
    assert result["request"]["reduction"] == "ring"
    modes = ("free", "fixed") if "fixed" in result else ("free",)
    for mode in modes:
        assert len(result[mode]) == 2
        for r, rank in enumerate(result[mode]):
            assert len(rank["steps"]) == result["request"]["steps"]
            for s in rank["steps"]:
                assert s["ring_messages"] == 2 * s["sum_calls"]
                assert s["ring_bytes"] == s["sum_input_bytes"]
                print(
                    mode,
                    r,
                    s["length"],
                    s["token"],
                    s["ring_messages"],
                    s["ring_bytes"],
                )
    for n in (4096, 110592):
        print("illustrative TP4", n, estimate(4, n))
        for placement in ("stage", "split"):
            print(placement, traffic(placement, n))


def streams(data):
    delta, intersections = [], []
    for row in data["pairs"]:
        serial, parallel = row["serial"], row["parallel"]
        for a, b, c, d, e in (serial, parallel):
            assert 0 <= a <= b <= e and 0 <= c <= d <= e
        assert serial[1] <= serial[2]
        delta.append(serial[4] - parallel[4])
        a, b, c, d, _ = parallel
        intersections.append(max(0, min(b, d) - max(a, c)))
    for name in ("serial", "parallel"):
        times = [
            (b - a, d - c, max(0, min(b, d) - max(a, c)), e)
            for r in data["pairs"]
            for a, b, c, d, e in [r[name]]
        ]
        print(
            name,
            "median ms (mm,copy,overlap,join)",
            [round(median(col), 6) for col in zip(*times)],
        )
    print(
        "paired median ms",
        round(median(delta), 6),
        "wins",
        sum(d > 0 for d in delta),
        "/",
        len(delta),
    )

    pairs = list(enumerate(zip(delta, intersections, strict=True), 1))
    print("overlap but slower", [i for i, (s, t) in pairs if t > 0 and s < 0])
    print("saved more than overlap", [i for i, (s, t) in pairs if s > t])


def intervals(data):
    for name, source in data.items():
        x = source["us"]
        assert 0 <= x["both"] <= min(x["ep"], x["mm"])
        assert x["ep"] + x["mm"] - x["both"] <= x["any"]
        print(name, x, "sample", source["sample"])
        print(
            "intersecting pairs",
            source["overlapping_pairs"],
            "same stream",
            source["same_stream_detail"],
        )


if __name__ == "__main__":
    checks = {
        "blocks": blocks,
        "rows": rows,
        "wait": wait,
        "ring-qwen": qwen,
        "streams": streams,
        "intervals": intervals,
    }
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("item", nargs="?", default="all", choices=["all", *checks])
    p.add_argument("--file", type=Path, help="one fresh result instead of saved JSON")
    a = p.parse_args()
    if a.file and a.item == "all":
        p.error("choose one item with --file")
    for k, check in checks.items():
        if a.item in ("all", k):
            check(json.loads((a.file or SAVED / (k + ".json")).read_text()))
