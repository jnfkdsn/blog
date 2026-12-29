"""Read the observations with the Python standard library. Run without -O."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "results/overlap"
GROUPS = {
    "16": "duo serial pair deep pace",
    "17": "pair chunk limit early grammar alternate boundaries",
    "18": "pressure enough reset cancel reuse boundaries",
    "19": "failure restart boundaries",
}


def events(file):
    records = [json.loads(line) for line in file.read_text().splitlines()]
    assert records and [r["i"] for r in records] == list(range(len(records))), file
    return records


def select(rows, event):
    return [r for r in rows if r["event"] == event]


def one(rows, event):
    (item,) = select(rows, event)
    return item


def verify_device(plan, d, execute, actual, history, init):
    # Walk the rows in GPU order. Model outputs are keyed by request, not by
    # position in the scheduler's dictionary. Here there are no drafts.
    offsets = d["offsets"]
    assert set(d["names"]) == set(actual) == set(plan["counts"])
    assert len(d["names"]) == len(set(d["slots"])) == len(plan["counts"])
    assert len(offsets) == len(d["names"]) + 1 and offsets[0] == 0
    assert offsets[-1] == len(d["ids"]) == len(d["positions"]) == len(d["writes"])
    assert len(set(d["writes"])) == offsets[-1]
    size = init["options"]["block_size"]
    pages = execute.get("pages")
    if init["case"] == "duo":
        # The requests have disjoint prefixes. B still owns both pages when
        # the next A is scheduled. A later CPU read can see a newer table.
        assert pages is not None and set(pages) == {"A", "B"}
        ids = pages["A"] + pages["B"]
        assert len(ids) == len(set(ids))
    for j, name in enumerate(d["names"]):
        a, b = offsets[j : j + 2]
        assert b - a == plan["counts"][name]
        assert execute["slots"][name] == d["slots"][j]
        request = plan["requests"][name]
        end = request["computed"]
        start = end - (b - a)
        assert d["positions"][a:b] == list(range(start, end))
        for position, address in zip(
            d["positions"][a:b], d["writes"][a:b], strict=True
        ):
            block, offset = divmod(position, size)
            assert size <= address < init["pool"] * size and offset == address % size
            if pages is not None:
                assert name in pages and 0 <= block < len(pages[name])
                page = pages[name][block]
                expected = page * size + offset
                assert address == expected, (plan["seq"], name, position, expected, address)
        assert d["position_after"][j] == end
        assert d["ids"][a:b] == history[name][start:end], (name, start, end)
        assert d["valid"][j] == int(not request["chunk"])
        if d["valid"][j]:
            assert actual[name] == [d["candidate"][j]] == [d["last"][j]]
            assert end == len(history[name])
            history[name].extend(actual[name])
        else:
            assert not actual[name]


def engine(rows, case, detail):
    init, end = one(rows, "init"), one(rows, "end")
    assert init["case"] == case and init["version"] == "0.36.0"
    cap = init["capacity"]
    assert not init["deferred_free"] and cap == (
        1 if case == "serial" else 3 if case == "deep" else 2
    )
    assert not any(
        end[k] for k in ("requests", "slots", "subscriptions", "queue", "deferred")
    )
    assert end["free"] == init["pool"] - 1
    plans, live, inputs, output, delivered = (
        {},
        [],
        {},
        defaultdict(list),
        defaultdict(list),
    )
    labels, actor, lengths = {}, {}, {}
    for e in select(rows, "add"):
        k = e["name"]
        lengths[k] = len(e["ids"])
        labels[k] = e["external"]
        inputs[k] = e["ids"].copy()
    assert (
        len({e["uid"] for e in select(rows, "add")})
        == len(labels)
        == len(select(rows, "add"))
    )
    tables = {}
    for t in ("execute", "sample", "read", "device", "confirm"):
        records = select(rows, t)
        tables[t] = {e["seq"]: e for e in records}
        assert len(tables[t]) == len(records)
    marks = []
    chunks = []
    cancelled = set()
    for e in rows:
        t = e["event"]
        n = e.get("seq")
        if detail and t in ("preempt", "abort", "reset", "mask", "sample", "read"):
            print(
                " ",
                e["i"],
                t,
                {k: v for k, v in e.items() if k not in ("i", "event", "requests")},
            )
        if t == "add":
            actor[e["external"]] = e["name"]
        if t == "abort":
            assert (
                e["name"] not in e["subscriptions"] and e["name"] not in e["requests"]
            )
            cancelled.add(e["name"])
        if t == "reset":
            assert e["success"]
            inputs["A"] = one(rows, "add")["ids"].copy()
        if t == "execute":
            assert len(set(e["slots"].values())) == len(e["slots"])
        if t == "schedule":
            assert n == len(plans) + 1 and e["queue"] == live
            plans[n] = e
            work = e["counts"]
            marks.append(f"+{n}" if work else f"+{n}ø")
            exec_event = tables["execute"][n]
            confirm = tables["confirm"][n]
            assert e["i"] < exec_event["i"] < confirm["i"]
            live.append(n)
            assert len(live) <= cap
            if work:
                sample = tables["sample"][n]
                assert exec_event["i"] < sample["i"] < confirm["i"]
                if cap > 1:
                    read = tables["read"][n]
                    assert sample["i"] < read["i"] < confirm["i"] and read["copy_after"]
                    assert not sample["done"]
                if e["grammar_wait"]:
                    prior = [
                        j for j in live[:-1] if work.keys() & plans[j]["counts"].keys()
                    ]
                    assert prior and all(
                        exec_event["i"] < tables["confirm"][j]["i"] < sample["i"]
                        for j in prior
                    )
                verify_device(
                    e, tables["device"][n], exec_event, confirm["sampled"], inputs, init
                )
            if detail:
                print(
                    " ",
                    e["i"],
                    "plan",
                    n,
                    work,
                    "remove",
                    e["retired"],
                    "slots after execute",
                    exec_event["slots"],
                )
        elif t == "confirm":
            assert live.pop(0) == n
            assert e["queue"] == [j for j in live if j != e["deferred"]]
            if e["deferred"] is not None:
                assert e["deferred"] in live and plans[e["deferred"]]["grammar_wait"]
            marks.append(f"-{n}")
            for k, (ids, reason) in e["sent"].items():
                assert k not in cancelled
                assert ids == e["sampled"][k]
                output[k].extend(ids)
            if detail:
                print(
                    " ",
                    e["i"],
                    "settle",
                    n,
                    "runner",
                    e["sampled"],
                    "publish",
                    e["sent"],
                    "deferred",
                    e["deferred"],
                )
        elif t == "step":
            assert e["queue"] == live and len(live) < cap
            for external, ids, finished in e["delivered"]:
                k = actor[external]
                assert k not in cancelled
                delivered[k].extend(ids)
                assert delivered[k] == output[k]
                chunks.append((k, len(ids), finished))
            if detail:
                print(
                    " ",
                    e["i"],
                    "queue",
                    live,
                    "free",
                    e["free"],
                    "return",
                    e["delivered"],
                )
        if t in ("schedule", "step", "confirm", "reset", "abort"):
            for k, r in e["requests"].items():
                assert r["flight"] == sum(plans[j]["counts"].get(k, 0) for j in live)
                assert 0 <= r["stale"] <= r["flight"] and r["reserve"] == r["steps"]
                assert r["known"] == lengths[k] + r["outputs"]
                if detail and t in ("schedule", "confirm"):
                    print(
                        "   ",
                        k,
                        "K C F P H Z",
                        *(
                            r[j]
                            for j in (
                                "known",
                                "computed",
                                "flight",
                                "reserve",
                                "steps",
                                "stale",
                            )
                        ),
                    )
                if r["reserve"] and r["status"] == "RUNNING":
                    assert r["known"] + r["reserve"] - 1 == r["computed"]
    active = {j for j, e in plans.items() if e["counts"]}
    assert active == set(tables["device"]) == set(tables["sample"])
    assert set(tables["read"]) == (active if cap > 1 else set())
    assert set(tables["execute"]) == set(tables["confirm"]) == set(plans)
    assert not live and delivered == output
    for a in select(rows, "add"):
        k = a["name"]
        if k not in ("waiting", "old"):
            assert sum(x == k and last for x, _, last in chunks) == 1
            assert len(delivered[k]) == (1 if case == "early" else a["limit"])
    print(case, " ".join(marks), dict(delivered))
    if case == "duo":
        for j in (1, 2):
            assert tables["execute"][j]["held"] == tables["device"][j]["names"]
            assert not tables["sample"][j]["held"]
            assert tables["execute"][j]["pages"] == tables["sample"][j]["pages"]
        p, q = (tables["execute"][j]["pages"] for j in (1, 2))
        assert q["B"] == p["B"] and q["A"][:-1] == p["A"]
        first = tables["confirm"][1]
        assert set(first["requests"]) == {"A"} and set(first["subscriptions"]) == {
            "A",
            "B",
        }
        assert "B" in first["slots"] and "B" not in tables["execute"][3]["slots"]
        assert plans[3]["retired"] == ["B"] and not plans[3]["counts"]
        assert plans[4]["retired"] == ["A"] and not plans[4]["counts"]
        print(
            "  pages", tables["execute"][1]["pages"], "→", tables["execute"][2]["pages"]
        )
    if case in ("pair", "deep", "pace", "serial"):
        assert sum(d["i"] < tables["confirm"][1]["i"] for d in plans.values()) == cap
        assert [size for _, size, _ in chunks] == (
            [1, 3, 1] if case == "pace" else [1] * 5
        )
        print("  DELTA sizes", [size for _, size, _ in chunks])
        if case == "pace":
            assert [size for _, size, _ in chunks] == [1, 3, 1]
    if case == "chunk":
        assert [
            next(iter(p["counts"].values())) for p in plans.values() if p["counts"]
        ] == [32, 23, 1]
        assert tables["confirm"][1]["requests"]["B"]["reserve"] == 1
    if case in ("early", "limit"):
        assert len(active) == (2 if case == "early" else 1)
        assert tables["confirm"][1]["sent"]["A"][1] == (
            "stop" if case == "early" else "length"
        )
        if case == "early":
            assert (
                tables["confirm"][2]["sampled"]["A"]
                and not tables["confirm"][2]["sent"]
            )
    if case == "alternate":
        expected = [24, 55, 23, 56]
        masks = select(rows, "mask")
        assert len(masks) == len(expected)
        assert delivered["G"] == expected
        for i, m in enumerate(masks):
            n = m["seq"]
            assert m["prefix"] == expected[:i] and m["allowed"] == [expected[i]]
            assert tables["execute"][n]["i"] < m["i"] < tables["sample"][n]["i"]
            if i:
                assert (
                    plans[n]["grammar_wait"] and tables["confirm"][n - 1]["i"] < m["i"]
                )
            print("  mask", n, m["prefix"], "→", m["allowed"])
    if case in ("grammar", "alternate"):
        assert any(p["grammar_wait"] for p in plans.values())
    if case == "reuse":
        first, second = [tables["device"][j] for j in (1, 2)]
        old, new = [[x // 16 for x in d["writes"][::16]] for d in (first, second)]
        print("  pages", old, "→", new)
        assert len(set(old)) == len(set(new)) == 9 and new == old[::-1], (
            "Expected all nine pages in reverse order"
        )
        for pages, device in ((old, first), (new, second)):
            assert device["writes"] == [
                16 * page + j for page in pages for j in range(16)
            ]
        assert delivered["control"] == delivered["retry"]
        assert tables["execute"][2]["i"] < tables["confirm"][1]["i"]
    if case in ("reuse", "cancel"):
        adds = {e["name"]: e for e in select(rows, "add")}
        aborts = select(rows, "abort")
        expected = ["waiting", "old", "retry"] if case == "cancel" else ["old"]
        assert [r["name"] for r in aborts] == expected
        abort = next(r for r in aborts if r["name"] == "old")
        if case == "cancel":
            assert adds["waiting"]["i"] < aborts[0]["i"] < adds["old"]["i"]
            assert plans[1]["retired"] == ["waiting"]
            assert (
                aborts[-1]["i"] > select(rows, "step")[-1]["i"]
                and not aborts[-1]["slots"]
            )
        assert labels["old"] == labels["retry"] == "same"
        x1, x2 = tables["execute"][1], tables["execute"][2]
        assert (
            x1["i"]
            < abort["i"]
            < adds["retry"]["i"]
            < plans[2]["i"]
            < x2["i"]
            < tables["confirm"][1]["i"]
        )
        assert abort["queue"] == [1] and abort["free"] == init["pool"] - 1
        assert not abort["subscriptions"] and not abort["requests"]
        assert plans[2]["retired"] == ["old"] and list(plans[2]["counts"]) == ["retry"]
        slot = x1["slots"]["old"]
        assert x1["slots"] == abort["slots"] == {"old": slot} and x2["slots"] == {
            "retry": slot
        }
        print("  same request slot", slot, "old → retry")
        assert (
            "old" in tables["confirm"][1]["sampled"]
            and not tables["confirm"][1]["sent"]
        )
    if case in ("pressure", "reset"):
        p = one(rows, "preempt")
        assert p["after"]["stale"] == p["before"]["flight"] > 0
        assert p["after"]["drop"] == (case == "reset")
        if case == "pressure":
            q = tables["confirm"][2]
            assert p["after"]["stale"] == 64
            assert q["sent"]["Q"][0] and q["requests"]["Q"]["known"] == 129
            assert not any(
                q["requests"]["Q"][field]
                for field in ("computed", "flight", "stale", "reserve")
            )
            resume = next(
                e for e in plans.values() if e["seq"] > 2 and "Q" in e["counts"]
            )
            assert resume["i"] > q["i"] and tables["device"][resume["seq"]][
                "positions"
            ] == [128]
        else:
            old = tables["confirm"][1]
            assert (
                old["sampled"]["A"] and not old["sent"] and tables["confirm"][2]["sent"]
            )
            assert (old["before"]["A"]["flight"], old["before"]["A"]["stale"]) == (
                32,
                16,
            )
            assert (
                old["requests"]["A"]["reserve"] == 1
                and not old["requests"]["A"]["stale"]
            )
    if case == "enough":
        assert not select(rows, "preempt")
    return dict(delivered)


def process(root, case):
    front = events(root / case / "front.txt")
    assert not one(front, "closed")["alive"]
    if case == "restart":
        assert one(front, "submitted")["name"] == "later"
        assert (
            one(front, "yield")["end"]
            and one(front, "yield")["name"] == "later"
            and not select(front, "error")
        )
        print(case, one(front, "start"), one(front, "yield"))
        return
    core = events(root / case / "core.txt")
    assert one(front, "start")["child"] == one(core, "start")["pid"]
    ids = {e["name"]: e["uid"] for e in select(front, "submitted")}
    short = ids["short"]
    a, b = select(front, "timeout")
    assert a["protected"] and not a["cancelled"] and short in a["waiting"]
    assert not b["protected"] and b["cancelled"] and not b["waiting"]
    assert a["i"] < one(front, "abort")["i"] < b["i"] and one(front, "abort")[
        "ids"
    ] == [short]
    assert any(e["end"] and e["name"] == "healthy" for e in select(front, "yield"))
    fault = {ids["faultA"], ids["faultB"]}
    assert set(one(front, "ready")["waiting"]) == fault
    hit = one(core, "inject")
    assert hit["gate"] and any(fault & set(d) for d in core[hit["i"] - 1]["pending"])
    assert hit["i"] < one(core, "notify")["i"] < one(core, "closed")["i"]
    received = {e["uid"] for e in select(core, "received")}
    assert ids["healthy"] in received
    assert len(set(ids.values())) == len(ids)
    assert not any(
        r["name"] in ("later", "faultA", "faultB") for r in select(front, "yield")
    )
    assert one(front, "death_frame")["dead"]
    assert received <= set(ids.values()) and received & fault
    assert (
        one(core, "notify")["i"]
        < one(core, "notified")["i"]
        < one(core, "shutdown")["i"]
    )
    first = select(front, "propagate")[0]
    assert (
        one(front, "death_frame")["i"] < first["i"] and set(first["waiting"]) == fault
    )
    errors = select(front, "error")
    assert len(errors) == 3 and {e["name"] for e in errors} == {
        "faultA",
        "faultB",
        "later",
    }
    assert all(e["error"] == "EngineDeadError" and e["i"] > first["i"] for e in errors)
    assert "later" not in ids and not one(front, "joined")["alive"]
    assert one(front, "joined")["exitcode"] not in (0, None)
    assert one(front, "settled")["dead"] and first["error"] == "EngineDeadError"
    print(
        "  fault registered",
        sorted(fault),
        "received by core",
        sorted(fault & received),
    )
    print("  failed call", core[hit["i"] - 1])
    print(
        case,
        "timeouts",
        a,
        b,
        "errors",
        errors,
        "join",
        one(front, "joined"),
        "close",
        one(front, "closed"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chapter", choices=[*GROUPS, "all"])
    p.add_argument("--case")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--root", type=Path, default=DEFAULT)
    args = p.parse_args()
    cases = GROUPS.get(args.chapter, " ".join(GROUPS.values())).split()
    if args.case and args.case not in cases:
        p.error("Select from: " + " ".join(cases))
    outputs = {}
    for case in [args.case] if args.case else dict.fromkeys(cases):
        if case in ("failure", "restart"):
            process(args.root, case)
        elif case == "boundaries":
            data = json.loads((args.root / "boundaries.txt").read_text())
            assert data["stop"] == [False, True]
            assert [r["fences"] for r in data["pool"]] == [[], [], [8]]
            assert data["pool"][-1]["returned"] == [[], [], [41, 40]]
            assert [r["waits"] for r in data["reply"]] == [[4, 1, 0]] * 2
            assert [r["result"] for r in data["reply"]] == [
                ["left", "right"],
                "RPC call to read timed out.",
            ]
            print(case, data)
        else:
            outputs[case] = engine(
                events(args.root / (case + ".txt")), case, args.detail
            )
    for pair in (
        ("pair", "deep"),
        ("serial", "pair"),
        ("pair", "pace"),
        ("pressure", "enough"),
    ):
        if all(k in outputs for k in pair):
            assert outputs[pair[0]] == outputs[pair[1]], pair


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    main()
