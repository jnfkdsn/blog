"""CPU replay for the supplied public vLLM 0.36.0 records. Python 3.10+."""

from pathlib import Path
import argparse
import json
from math import ceil
from statistics import median, quantiles

DATA = Path(__file__).resolve().parents[1] / "results/regression"
MIB = 2**20


def load(name):
    return json.loads((DATA / (name + ".json")).read_text())


def history():
    records = load("dispatch")
    for name, rows in records.items():
        assert len(rows) == 10
        for r, n, q, mode, padded, requests in rows:
            mixed = [1, 2, 4, 8, 16, 24]
            p = min(x for x in mixed if x >= n)
            f = min(3 * ceil(x / 3) for x in mixed if 3 * ceil(x / 3) >= n)
            if q == 3 and (name != "prev" or f <= p):
                want = ("FULL", f, f // 3)
            elif name == "prev" and f < p:
                want = ("NONE", n, r)
            else:
                want = ("PIECEWISE", p, None)
            assert (mode, padded, requests) == want, (name, r, n, want)
    assert records["changed"] == records["current"]
    print(
        "dispatch: old → current",
        [
            (a[:3], a[3:5], b[3:5])
            for a, b in zip(records["prev"], records["current"])
            if a != b
        ],
    )


def verify(d):
    """Relate decisions to model inputs. A device record is appended after draining."""
    events = d["events"]
    mode = d["mode"]
    compiled = mode in ("ag", "sg", "guard")
    queued = mode in ("ae", "ag", "guard")
    assert d["depth"] == 1 + queued and d["blocks"] == 292
    assert d["scheduler"] == ("AsyncScheduler" if queued else "Scheduler")
    assert d["graph"] == ("FULL_AND_PIECEWISE" if compiled else "NONE")
    assert d["guard"] == (mode == "guard")

    def all_events(key):
        return [x for x in events if x["event"] == key]

    def by_number(key):
        rows = all_events(key)
        values = {x["number"]: x for x in rows}
        assert len(values) == len(rows)
        return values

    plan = by_number("plan")
    route = by_number("route")
    raw = by_number("confirm")
    device = by_number("device")
    assert all(set(e["sent"]).issubset(e["raw"]) for e in raw.values())
    assert set(device) == set(route) == {i for i, b in plan.items() if b["counts"]}
    req = {x["name"]: x for x in all_events("add")}
    assert (
        req["old"]["external"] == req["retry"]["external"] == "same"
        and req["old"]["key"] != req["retry"]["key"]
    )
    stream = {k: [] for k in req}
    for e in events:
        if "refs" in e:
            assert all(
                n == 1 for n in e["refs"].values()
            )  # no simultaneous sharers here
            assert d["blocks"] == e["free"] + len(e["refs"]) + 1 and all(
                n > 0 for n in e["refs"].values()
            )
    assert set(plan[1]["counts"]) == {"A", "B"} and plan[2]["counts"] == {"A": 1}
    assert plan[2]["pending"] == ([1] if queued else [])
    assert raw[1]["pending"] == ([2] if queued else [])
    assert (events.index(plan[2]) < events.index(raw[1])) == queued
    btail = plan[1]["pages"]["B"][-1]
    assert (btail != plan[2]["pages"]["A"][-1]) == queued
    assert all(str(p) in plan[2]["refs"] for p in plan[1]["pages"]["B"]) == queued
    assert set(plan[2]["refs"]) == {
        str(p)
        for p in plan[2]["pages"]["A"] + (plan[1]["pages"]["B"] if queued else [])
    }
    assert set(raw[1]["refs"]) == {
        str(p) for p in (plan[2] if queued else plan[1])["pages"]["A"]
    }
    for i in sorted(device):
        b = device[i]
        a = plan[i]
        desc = route[i]
        n = sum(a["counts"].values())
        assert set(b["names"]) == set(a["counts"]) == set(raw[i]["raw"])
        assert (
            b["starts"][0] == 0
            and b["starts"][-1] == len(b["ids"]) == len(b["pos"]) == n
        )
        assert len(set(b["slots"])) == len(b["names"])
        assert len(set(b["writes"][:n])) == n and len(set(b["names"])) == len(
            b["names"]
        )
        # All one-row steps here are decode or a one-row suffix on a full prefix.
        graph = compiled and (mode != "guard" or n in (1, 43))
        expected = (
            ("NONE", n, 0)
            if not graph
            else (("FULL", 1, 1) if n == 1 else ("PIECEWISE", 64, 29))
        )
        assert (desc["path"], desc["rows"], b["replays"]) == expected, (i, desc)
        assert len(b["writes"]) == desc["rows"] and all(
            w == -1 for w in b["writes"][n:]
        )
        for j, k in enumerate(b["names"]):
            l, r = b["starts"][j : j + 2]
            assert r - l == a["counts"][k] and b["take"][j] == r - 1
            history = req[k]["ids"] + stream[k]
            end = len(history)
            start = end - (r - l)
            assert start == (16 if k == "suffix" else 0 if not stream[k] else end - 1)
            assert b["ids"][l:r] == history[start:] and b["pos"][l:r] == list(
                range(start, end)
            )
            table = b["table"][j]
            assert end == b["lengths"][j] and len(table) == ceil(end / 16)
            assert a["pages"][k][: len(table)] == table and all(
                a["refs"][str(p)] > 0 for p in table
            )
            assert len(set(table)) == len(table) and all(
                0 < p < d["blocks"] for p in table
            )
            assert b["writes"][l:r] == [
                table[t // 16] * 16 + t % 16 for t in range(start, end)
            ]
            assert raw[i]["raw"][k] == [b["top"][j]]
            if k != "old" or not queued:
                assert raw[i]["sent"][k][0] == [b["top"][j]]
            stream[k].append(b["top"][j])
    assert (
        stream["A"] == [6602, 11]
        and stream["B"] == [12095]
        and stream["suffix"] == [11]
    )
    assert stream["old"] == [220] and stream["retry"] == [198, 220]
    assert stream["reuse"] == stream["control"] == [319, 197]

    def key(k):
        return next(i for i, t in device.items() if k in t["names"])

    old = key("old")
    retry = key("retry")
    (abort,) = all_events("abort")
    assert not abort["refs"] and abort["pending"] == ([old] if queued else [])
    assert "old" in plan[retry]["retired"]
    assert device[old]["writes"][32] == device[retry]["writes"][0]
    if queued:
        assert events.index(abort) < events.index(plan[retry]) < events.index(raw[old])
        assert not raw[old]["sent"] and raw[old]["pending"] == [retry]
    else:
        assert events.index(raw[old]) < events.index(abort)
    deliveries = [o for e in all_events("step") for o in e["out"]]
    assert [t for k, ids, _, _ in deliveries if k == "same" for t in ids] == (
        [] if queued else [220]
    ) + [198, 220]
    assert next(o[3] for o in deliveries if o[0] == "suffix") == 16
    (rotate,) = all_events("rotate")
    assert not rotate["pending"] and not rotate["refs"]
    assert device[1]["table"][0][0] == device[key("suffix")]["table"][0][0]
    assert (
        device[old]["table"][0][0]
        == rotate["page"]
        == device[key("reuse")]["table"][0][0]
        != device[key("control")]["table"][0][0]
    )
    assert events[-1] == dict(event="end", free=291, refs={}, pending=[])
    print(
        mode,
        route[1]["path"],
        route[1]["rows"],
        "→",
        route[2]["path"],
        "replays",
        device[1]["replays"],
        device[2]["replays"],
        "A writes",
        device[2]["writes"],
        "pending at cancel",
        abort["pending"],
    )


def chapter31():
    history()
    for mode in ["se", "ae", "sg", "ag", "guard"]:
        verify(load(mode))
    metrics = load("compare")
    for key in ("se-ae", "se-sg", "se-ag", "se-guard", "ag-guard"):
        data = metrics[key]["scores"]
        assert len(data) == 13 and all(
            0 <= v["tv"] <= 1 and v["top"][0] == v["top"][1] for v in data.values()
        )
        if key in ("ag-guard", "se-ae"):
            assert all(v["tv"] == v["linf"] == 0 for v in data.values())
        print(key, "max TV", round(max(v["tv"] for v in data.values()), 7))
    for k in ("se", "ae", "sg", "ag", "guard"):
        m = metrics[k]
        assert (
            m["new_data"]["words"] > 0
            and m["prefix"]["words"] == m["rewrite"]["words"] == 0
        )
        assert m["suffix"]["linf"] == 0 and all(
            t["linf"] == 0 for t in m["continuation"]
        )
    for k in ("A@15", "B@16", "A@16"):
        m = metrics["se-ag"]["scores"][k]
        print(k, "gap", m["gap"], "2ε", 2 * m["linf"], "TV", round(m["tv"], 7))


def capacity(d):
    b = d["blocks"]
    if d["fixed_bytes"]:
        assert b == d["fixed_bytes"] // (28 * 65536) and not d["memory"]["extensible"]
        return
    x = d["ext"]
    f = d["fit"]
    start = x["init_free_memory"]
    free = x["free_memory"]
    mapped = x["committed_bytes"]
    peak = x["transient_peak_bytes"]
    reserve = x["torch_reserve_growth_bytes"]
    margin = max(x["margin_floor"], int(x["margin_fraction"] * peak))
    net = start - free - mapped
    budget = max(
        0, min(x["requested_memory"] - net, free + mapped - margin) - max(peak, reserve)
    )
    assert x["allowed"] == budget

    def size(n):
        g = f["granule"]
        return sum(ceil(s * n / g) * g for s in f["strides"])

    assert b == f["count"] and size(b) == f["bytes"] <= budget
    assert b == f["capacity"] or budget < size(b + 1) == f["next_bytes"]
    print("budget MiB", round(budget / MIB, 3), "fit", b, "next MiB", size(b + 1) / MIB)


def ms(v):
    return round(v / 1e6, 3)


def check_load(tag):
    d = load("pressure-" + tag)
    capacity(d)
    rows = d["batches"]
    assert d["free"] == d["blocks"] - 1
    assert len(d["answers"]) == 4 and all(len(t) == 48 for t in d["answers"].values())
    first = next(t["batch"] for t in rows if "3" in t["counts"])
    work = sum(sum(t["counts"].values()) for t in rows)
    failed = len(d["failed_slots"])
    victims = len(d["victims"])
    assert victims == sum(len(t["preempted"]) for t in rows)
    if "partial" not in tag:
        assert work == 3004 and not victims
        if d["blocks"] == 160:
            assert first == 52 and [x["batch"] for x in d["failed_slots"]] == list(
                range(11, 52)
            )
            assert all(
                t["request"] == "3" and t["computed"] == 0 for t in d["failed_slots"]
            )
        else:
            assert first == 11 and not failed
    widths = [sum(t["counts"].values()) for t in rows]
    eligible = [i for i, n in enumerate(widths) if 33 <= n <= 42 or 65 <= n <= 85]
    print(
        tag, "batch widths", sorted(set(widths)), "within changed intervals", eligible
    )
    assert eligible == ([54] if "partial" in tag else [])
    clean = load("load-" + tag)
    z = clean["times_ns"]["burst"]
    assert clean["blocks"] == d["blocks"] and len(z) == 7
    assert all(s["tokens"] == d["answers"] for s in z)
    print(
        tag,
        d["blocks"],
        "first #3",
        first,
        "failures/victims",
        failed,
        victims,
        "rows",
        work,
        "ms to #3/drain",
        ms(median(s["first"]["3"] for s in z)),
        ms(median(s["drain"] for s in z)),
    )


def ids(row):
    return [t for _, tokens, _, _ in row["frames"] for t in tokens]


def client(row):
    visible = [t for t, _, s, _ in row["frames"] if s]
    delay = row["delay_ns"]
    first = delay + visible[0] if visible else None
    end = delay + row["done_ns"] if row["status"] == "done" else None
    gaps = [b - a for a, b in zip(visible, visible[1:])]
    valid = bool(
        row.get("http") == 200
        and end is not None
        and len(ids(row)) == row["n"]
        and row.get("usage", [None, None])[1] == row["n"]
        and row["frames"]
        and row["frames"][-1][3] == "length"
    )
    hit = bool(valid and first is not None and first <= 40000000 and end <= 150000000)
    return dict(ok=valid, first=first, end=end, hit=hit, gaps=gaps)


def audit(m):
    d = load("audit-" + m)
    assert d["resets"] == {"after_warmup": True, "before_reference": True}
    cut, retry, ref = d["requests"]
    assert retry["usage"] == ref["usage"] == [33, 4, 0]
    assert [r["case"] for r in d["requests"]] == ["cut", "retry", "reference"]
    events = d["core"]
    assert cut["external"] == retry["external"] != ref["external"]
    assert cut["status"] == "closed" and ids(cut) == [12095] and "done_ns" not in cut
    assert client(retry)["ok"] and client(ref)["ok"] and ids(retry) == ids(ref)
    assert "".join(t[2] for t in retry["frames"]) == "".join(
        t[2] for t in ref["frames"]
    )
    old = d["aborts"][0][0]
    assert events[0]["guard"] == (m == "guard")
    attempts = [
        (i, next(iter(e["counts"])))
        for i, e in enumerate(events)
        if e["event"] == "execute"
        and e["counts"]
        and next(iter(e["counts"].values())) == 33
        and next(iter(e["counts"])).startswith(cut["external"] + "-")
    ]
    (i, key), (j, new) = attempts
    assert key == old != new
    # Identify the *first* execution by identity before checking its width.
    refs = [
        (n, e, u)
        for n, e in enumerate(events)
        if e["event"] == "execute"
        for u in e["counts"]
        if u.startswith(ref["external"] + "-")
    ]
    assert refs
    k, first, ref_id = refs[0]
    assert j < k and {u for _, _, u in refs} == {ref_id}
    assert first["counts"] == {ref_id: 33}
    assert [t for e in events[k:] for t in e.get("sent", {}).get(ref_id, [])] == ids(
        ref
    )
    for e in [events[i], events[j], first]:
        assert (e["path"], e["replays"]) == (
            (["NONE", 33], 0) if m == "guard" else (["PIECEWISE", 64], 29)
        )
    stop = next(
        n
        for n, e in enumerate(events)
        if e["event"] == "abort" and old in e["before"] and old not in e["after"]
    )
    assert i < stop < j
    late = [e for e in events[stop:] if e["event"] == "confirm" and old in e["ids"]]
    for e in events:
        if e["event"] == "confirm":
            assert set(e["sent"]).issubset(e["ids"]), (
                "delivered to a request outside this batch"
            )
    assert len(late) == 2 and all(not e["sent"] for e in late)
    assert any(new in e["active"] for e in late)
    assert [t for e in events[:stop] for t in e.get("sent", {}).get(old, [])] == ids(
        cut
    )
    assert all(old not in e.get("sent", {}) for e in events[stop:])
    assert [t for e in events for t in e.get("sent", {}).get(new, [])] == ids(retry)
    assert not events[-1]["active"] and events[-1]["free"] == events[0]["capacity"] - 1
    print(
        m,
        "late confirmations",
        len(late),
        "during retry",
        sum(new in e["active"] for e in late),
        "retry",
        ids(retry),
    )


def report(name, d):
    rows = d["requests"]
    assert len(rows) == len(d["plan"]) and len({r["case"] for r in rows}) == len(rows)
    for x, y in zip(rows, d["plan"]):
        assert x["case"] == y["case"] and x["intent_ms"] == y["at"] and x["n"] == y["n"]
    for k in sorted({r["kind"] for r in rows}) + [None]:
        sub = [client(r) for r in rows if k is None or r["kind"] == k]

        def med(v):
            return ms(median(v)) if v else "—"

        print(
            name,
            k or "all",
            "planned/complete/hit",
            len(sub),
            sum(x["ok"] for x in sub),
            sum(x["hit"] for x in sub),
            "median first/gap/end ms",
            med([x["first"] for x in sub if x["first"] is not None]),
            med([a for x in sub for a in x["gaps"]]),
            med([x["end"] for x in sub if x["end"] is not None]),
        )
    return rows


def edge(d):
    assert set(d["paths"]) == {"85", "86", "43+42", "43+43"}
    assert len(d["pairs"]) == 96
    for tag, paths in d["paths"].items():
        width = sum(map(int, tag.split("+")))
        base = [["PIECEWISE", 128]]
        assert paths == {"ag": base, "guard": [["NONE", 85]] if width == 85 else base}
        samples = [r for r in d["pairs"] if r["case"] == tag]
        assert [r["trial"] for r in samples] == list(range(24))
        groups = {"ag": [], "guard": []}
        for r in samples:
            assert sorted(r["order"]) == ["ag", "guard"]
            assert r["ag"]["tokens"] == r["guard"]["tokens"]
            tokens = r["ag"]["tokens"]
            assert set(tokens) == {str(i) for i in range(len(tag.split("+")))}
            assert all(len(v) == 1 for v in tokens.values())
            assert min(r["ag"]["ns"], r["guard"]["ns"]) > 0
            groups[r["order"][0]].append((r["guard"]["ns"] - r["ag"]["ns"]) / 1e6)
        assert len(groups["ag"]) == len(groups["guard"]) == 12
        delta = groups["ag"] + groups["guard"]
        print(
            d["seed"],
            tag,
            "quartiles ms",
            [round(x, 3) for x in quantiles(delta, method="inclusive")],
            "faster",
            sum(x < 0 for x in delta),
            "AG first / Guard first",
            [round(median(v), 3) for v in groups.values()],
        )


def times():
    for seed in (71, 83, 97):
        rec = load(f"edge-{seed}")
        assert rec["seed"] == seed
        edge(rec)
    for m in ("se", "ae", "sg", "ag", "guard"):
        t = load("time-" + m)["times_ns"]["pair"]
        assert len(t) == 21 and all(
            r["tokens"] == dict(A=[6602, 11], B=[12095]) for r in t
        )
        print(
            m,
            "pair first/finish/drain ms",
            ms(median(r["first"]["A"] for r in t)),
            ms(median(r["finish"]["A"] for r in t)),
            ms(median(r["drain"] for r in t)),
        )
    data = load("paired")["pairs"]
    for k in ("pair", "42", "43", "65", "86"):
        samples = [r for r in data if r["case"] == k]
        assert len(samples) == 24 and all(
            r["ag"]["tokens"] == r["guard"]["tokens"] for r in samples
        )
        delta = [
            min(r["guard"]["first"].values()) - min(r["ag"]["first"].values())
            for r in samples
        ]
        print(
            k,
            "paired first Δ ms",
            ms(median(delta)),
            "faster",
            sum(t < 0 for t in delta),
            "/",
            len(delta),
            "drain Δ",
            ms(median(r["guard"]["drain"] - r["ag"]["drain"] for r in samples)),
        )
    for m in ("se", "ae", "ag", "guard"):
        d = load("timeline-" + m)
        assert d["answers"] == dict(A=[6602, 11], B=[12095])
        groups = d["by_submission"]
        assert d["device"]["events"] == sum(g["events"] for g in groups.values())
        assert "unknown" not in groups
        assert d["api"].get("cudaGraphLaunch", 0) == {"ag": 30, "guard": 1}.get(m, 0)
        step = next(e for e in d["host_us"] if e[0] == "step1")
        print(
            m,
            "first step μs",
            step[-1],
            "GPU, batch 1 forward",
            groups["execute_model1"]["begin"],
            groups["execute_model1"]["end"],
        )


def first_difference():
    a, b, c = (load("diverge-" + m) for m in ("ae", "ag", "guard"))
    for v in (a, b, c):
        assert v["answers"] == load("pressure-" + v["mode"] + "-fixed")["answers"]
        for key in ("rows", "rerun"):
            for r in v[key]:
                u = r["request"]
                i = r["pos"] + 1 - 704
                expected = v["answers"][u][i] if key == "rows" else v["replay"][u][0]
                assert r["top"][0] == expected
                assert r["last"][r["names"].index(u)] == v["answers"][u][i - 1]
    for key in ("2", "1"):
        j = next(
            i
            for i, (x, y) in enumerate(zip(a["answers"][key], b["answers"][key]))
            if x != y
        )
        assert b["answers"][key] == c["answers"][key]
        rows = [next(t for t in d["rows"] if t["request"] == key) for d in (a, b)]
        assert all(t["pos"] == 703 + j for t in rows)
        print(
            "first disagreement",
            key,
            "input",
            j + 703,
            [(t["top"][:2], t["scores"][:2]) for t in rows],
            "rerun",
            a["replay"][key],
            b["replay"][key],
        )


def admission():
    r = load("resumed")
    assert r["batches"] == load("pressure-ag-total-partial")["batches"]
    x = r["victims"][0]
    assert x["request"] == "3" and x["computed"] == 369
    hit = r["resumed_lookup"]
    assert hit[0]["hit"] == 368 and hit[-1] == dict(request="3", batch=52, hit=288)
    assert (
        sum(t["counts"].get("3", 0) for t in r["batches"])
        == 751 + x["computed"] - hit[-1]["hit"]
    )
    print(
        "resumed hits",
        [
            (s["batch"], s["hit"])
            for i, s in enumerate(hit)
            if not i or s["hit"] != hit[i - 1]["hit"]
        ],
    )
    for mode in ("ae", "ag"):
        v = load("snapshot-" + mode)
        assert v["blocks"] == load("pressure-" + mode + "-total")["blocks"]
        items = v["after"]["pools"].values()
        assert all(
            p["reserved"] == p["active"] + p["whole_idle"] + p["split_idle"]
            for p in items
        )
        assert sum(p["reserved"] for p in items) == v["after"]["stats"]["reserved"]
        print(
            mode,
            "idle MiB (whole, split)",
            [
                round(sum(p[k] for p in items) / MIB, 3)
                for k in ("whole_idle", "split_idle")
            ],
        )


def batches(m):
    diagnostic = load("routes-" + m)
    launches = [e for e in diagnostic["core"] if e["event"] == "execute"]
    for w in range(8):
        for kind in ["target", "near", "long", "shared"]:
            e = next(
                e
                for e in launches
                if any(k.startswith(f"cmpl-{kind}-{w}-") for k in e["counts"])
            )
            n = sum(e["counts"].values())
            if kind == "target":
                target = ["NONE", 33] if m == "guard" else ["PIECEWISE", 64]
                assert (
                    n == 33
                    and e["path"] == target
                    and e["replays"] == (0 if m == "guard" else 29)
                )
            elif kind == "shared":
                assert n == 4 and e["path"] == ["FULL", 4] and e["replays"] == 1
            else:
                assert (
                    n == 189 and e["path"] == ["PIECEWISE", 192] and e["replays"] == 29
                )


def chapter32():
    times()
    for m in ("ae", "ag", "guard"):
        for b in ("fixed", "total"):
            check_load(m + "-" + b)
    check_load("ag-total-partial")
    check_load("guard-total-partial")
    admission()
    a, b = load("probe-ag"), load("pressure-guard-total-partial")
    assert a["batches"] == b["batches"] == load("resumed")["batches"]
    assert a["answers"] == b["answers"] == load("resumed")["answers"]
    for d, want in ((a, ("PIECEWISE", 64, 29)), (b, ("NONE", 38, 0))):
        assert set(d["probe"]) == {"54"}
        item = d["probe"]["54"]
        assert (
            item["rows"] == 38
            and (item["path"], item["padded"], item["replays"]) == want
        )
        assert item["names"] == ["1", "2", "3"] and item["pos"] == [750, 746, 703]
    v = load("probe-scores")
    assert v["same_answers"] and len(v["scores"]["54"]) == 3
    assert all(t["tv"] == t["linf"] == 0 for t in v["scores"]["54"])
    print("changed batch", 54, a["probe"]["54"], "→", b["probe"]["54"])
    first_difference()
    for m in ("ag", "guard"):
        audit(m)
        batches(m)
    src = load("stream-ag")
    for name in ("stream-guard", "stream-ag", "repeat-ag", "repeat-guard"):
        d = load(name)
        assert d["plan"] == src["plan"]
        rows = report(name, d)
        assert all(client(r)["ok"] for r in rows)
        assert all(r["usage"][2] == (32 if r["kind"] == "shared" else 0) for r in rows)
        assert all(ids(s) == ids(t) for s, t in zip(rows, src["requests"]))
        print(
            "first/done/both",
            sum(client(x)["first"] <= 40000000 for x in rows),
            sum(client(x)["end"] <= 150000000 for x in rows),
            sum(client(x)["hit"] for x in rows),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chapter", choices=("31", "32", "all"))
    p.add_argument(
        "--stream", type=Path, help="Report your own service.py stream run.json instead"
    )
    a = p.parse_args()
    if not __debug__:
        p.error("Run without -O: replay uses assertions.")
    if a.stream:
        report("local", json.loads(a.stream.read_text()))
    else:
        if a.chapter != "32":
            chapter31()
        if a.chapter != "31":
            chapter32()
