"""Read the communication records with Python alone. Keep assertions enabled."""

import argparse
import json
from pathlib import Path
from statistics import median

from paths import estimate, traffic

HERE = Path(__file__).resolve().parent
SAVED = HERE / "results"


def blocks(data):
    counts = [rank["exchange"]["send"] for rank in data]
    for d, rank in enumerate(data):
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
    for a, b in zip(*data, strict=True):
        assert a["plan"] == b["plan"] and a["group_seq"] == b["group_seq"]
        reduced = [x + y for x, y in zip(a["part"], b["part"], strict=True)]
        assert reduced == a["reduced"] == b["reduced"]
        expected = [
            sum(t["part"][t["rows"].index(k)] for t in (a, b)) for k in a["plan"]
        ]
        for item in (a, b):
            assert item["expected"] == expected
            assert item["restored"] == [
                reduced[item["rows"].index(k)] for k in item["plan"]
            ]
            assert (item["restored"] == expected) == (a["rows"] == b["rows"])
        print(
            a["group_seq"],
            a["rows"],
            b["rows"],
            reduced,
            "expected in plan order",
            expected,
        )


def wait(data):
    for case, pair in data.items():
        expected = {"cycle": ["error", "error"], "leave": ["error", "left"]}
        assert [log[-1]["data"] for log in pair] == expected.get(case, ["complete"] * 2)
        for r, log in enumerate(pair):
            assert all(a["us"] <= b["us"] for a, b in zip(log, log[1:]))
            order = "BA" if case == "cycle" and r == 1 else "AB"
            assert log[0]["groups"] == order and log[-1]["event"] == "result"
            status = log[-1]["data"]
            print(case, r, order, status)
            calls = [e for e in log if e["event"] in ("enter", "done", "backend_error")]
            count = {"complete": 2, "error": 1, "left": 0}[status]
            assert len(calls) == 2 * count
            for i in range(count):
                start, end = calls[2 * i : 2 * i + 2]
                assert start["event"] == "enter" and start["local"] == i
                assert start["group"] == end["group"] == order[i]
                assert start["group_seq"] == 0 and start["op"] == "SUM"
                if status == "complete":
                    assert (
                        end["event"] == "done"
                        and end["output"] == {"A": 3, "B": 21}[order[i]]
                    )
                else:
                    assert end["event"] == "backend_error"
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
    delta = []
    for row in data["pairs"]:
        serial, parallel = row["serial"], row["parallel"]
        assert serial[1] <= serial[2]
        delta.append(serial[4] - parallel[4])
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
