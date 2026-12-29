"""Read vLLM runner traces with Python 3.10+. All checks concern these specific cases."""

import argparse
import json
import math
from pathlib import Path


def records(root, tag):
    path = root / (tag + ".txt")
    if not path.is_file():
        raise SystemExit(f"缺少记录 {path}。仅复查一组时可指定 --case 组名。")
    print("读取", path)
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def events(data, key):
    return [e for e in data if e["event"] == key]


def check_batch(root, tag):
    """Reconstruct device input from host decisions. Single-card, no speculation."""
    data = records(root, tag)
    (config,) = events(data, "init")
    assert config["mode"] == tag
    assert config["version"] == "0.36.0" and not config["args"]["async_scheduling"]
    assert data[-1]["event"] == "end" and not data[-1]["active"]
    block = config["block"]
    requests = {u["uid"]: u for u in events(data, "add")}
    name = {uid: msg["name"] for uid, msg in requests.items()}
    known = {uid: msg["ids"].copy() for uid, msg in requests.items()}
    generated = {s: [] for s in name.values()}
    resident = {}
    (available,) = events(data, "available")
    free = available["free"].copy()
    assert sorted(free) == list(range(config["args"]["max_num_seqs"]))
    progress, pages, prefill = {}, {}, {}
    rows = []
    turns = events(data, "decision")
    assert turns and requests
    for t, d in enumerate(turns, 1):
        assert t == d["t"]

        def get(key):
            (obj,) = [e for e in data if e["t"] == t and e["event"] == key]
            return obj

        release = get("release")
        assert resident == release["before"], (tag, t, "before")
        for u in sorted(set(d["finished"] + d["preempted"])):
            if u in resident:
                free.append(resident.pop(u))
        assert resident == release["remaining"]
        for u, info in d["new"].items():
            assert u not in resident and info["known"] == known[u]
            resident[u] = free.pop()
            pages[u] = info["pages"].copy()
            progress[u] = info["start"]
            prefill[u] = len(known[u])
        for u, info in d["delta"].items():
            assert progress[u] == info["start"]
            pages[u].extend(info["pages"])
        g, b, v = get("gather"), get("inputs"), get("valid")
        assert resident == g["resident"]
        counts = d["counts"]
        ordered = sorted(counts, key=counts.get)
        assert ordered == b["uids"]
        assert g["idx"] == g["expanded"] == [resident[u] for u in ordered]
        assert g["cu"] == list(range(1 + len(ordered)))
        assert get("project")["shape"] == [len(ordered), 151936]
        assert b["offsets"][0] == 0 and b["offsets"][-1] == sum(counts.values())
        assert len(b["ids"]) == len(b["slots"]) == len(b["pos"]) == sum(counts.values())
        assert len(set(b["slots"])) == len(b["slots"])
        for field in ("count", "rejected", "candidate"):
            assert len(v[field]) == len(ordered)
        valid = {}
        for i, u in enumerate(ordered):
            p = progress[u]
            end = p + counts[u]
            left, r = b["offsets"][i : i + 2]
            assert r - left == counts[u] and b["take"][i] == r - 1
            assert g["start"][i] == p and g["seq"][i] == end
            assert g["prompt"][i] == len(requests[u]["ids"])
            assert g["prefill"][i] == prefill[u] and g["total"][i] == len(known[u])
            assert b["tables"][i] == pages[u][: (end + block - 1) // block]
            assert b["ids"][left:r] == known[u][p:end], (tag, t, name[u], "input")
            assert b["pos"][left:r] == list(range(p, end))
            expected = [pages[u][j // block] * block + j % block for j in range(p, end)]
            assert b["slots"][left:r] == expected, (tag, t, name[u], "slot")
            m = int(end >= prefill[u])
            assert v["count"][i] == m and v["rejected"][i] == 0
            token = v["candidate"][i]
            rows.append(
                (t, name[u], resident[u], i, p, end, left, r, expected[0], token, m)
            )
            if m:
                generated[name[u]].append(token)
                known[u].append(token)
                valid[name[u]] = generated[name[u]]
            progress[u] = end
        items = get("deliver")["items"]
        assert len(items) == len(valid)
        assert {a["name"]: a["ids"] for a in items} == valid, (tag, t, "return")
    assert len(turns) == len(events(data, "deliver"))
    assert {
        x["name"] for e in events(data, "deliver") for x in e["items"] if x["done"]
    } == set(generated)
    return data, rows


def progress(root, tag):
    _, rows = check_batch(root, tag)
    print(tag, "turn request state-slot batch start:end rows first-KV candidate valid")
    for t, u, s, i, p, q, left, r, kv, token, m in rows:
        print(t, u, s, i, f"{p}:{q}", f"{left}:{r}", kv, token, m)


def classify(root, tag):
    cases = records(root, tag)
    assert len(cases) == 12
    for item in cases:
        if "mode" in item:
            first, *rest = item["ids"]
            n, m, a, b = item["split"]
            num = len(rest)
            drafts = [f"D{i}" for i in range(num)]
            if item["mode"] == "ascending":
                assert item["ids"] == ["T", *drafts]
                assert (n, m, a, b) == (1, num, 1, 2 * num)
            else:
                assert item["mode"] == "release"
                assert item["ids"] == [*drafts, "T"]
                assert (n, m, a, b) == (num, 1, 2 * num, 1)
            print(item["mode"], "leading", first, "decode", n, a, "prefill", m, b)
        elif "d" in item:
            print("head size", item)
        else:
            assert item["prompt"] == (item["start"] < item["prefill"])
            print("gather", item)


def take(root, tag):
    data, _ = check_batch(root, tag)
    for e in events(data, "inputs"):
        print(e["t"], e["offsets"], "take", e["take"])


def layer(root, tag):
    data, _ = check_batch(root, tag)
    (w,) = events(data, "weights")
    print(
        "checkpoint files",
        w["checkpoint_files"],
        "read for reference",
        w["reference_files"],
    )
    assert 1 <= len(set(w["reference_files"])) <= w["checkpoint_files"]
    print("weight rows", w["parts"], "tied", w["tied"])
    assert w["tied"] and all(v[2] for v in w["parts"].values())
    past = []
    for e, b in zip(events(data, "layer"), events(data, "inputs"), strict=True):
        past.extend(b["slots"])
        assert e["addresses"] == past
        assert len(e["head0"]) == e["n"] == len(past)
        assert abs(sum(e["head0"]) - 1) < 1e-5
        print(
            "context",
            e["n"],
            "head 0 highest weight at",
            max(enumerate(e["head0"]), key=lambda x: x[1]),
        )
        for k, v in e["stats"].items():
            print(f"  {k:12} max {v['maximum']:.6g} relative {v['relative']:.6%}")
        print("vocab: token, device, FP32", e["leaders"])


def backend(root, tag):
    data, _ = check_batch(root, tag)
    for b, g, w, f, h in zip(
        *(events(data, k) for k in ("inputs", "gather", "write", "forward", "devices")),
        strict=True,
    ):
        assert b["t"] == f["t"] == w["t"] == h["t"] and all(w["equal"])
        assert len(b["ids"]) == w["checked"] == f["n"]
        if "fa" in f:
            assert b["offsets"] == f["cu"] and g["seq"] == f["lengths"]
        else:
            nd, np, qd, qp = f["split"]
            assert nd + np == len(b["uids"]) and qd + qp == f["n"]
            assert b["offsets"][nd] == qd
            for kind in ("prefill", "decode"):
                if kind in f:
                    print(
                        kind,
                        "workspace bytes",
                        f[kind]["workspace"],
                        "view",
                        f[kind]["view"],
                    )
            ptr = [0]
            for table in b["tables"]:
                ptr.append(ptr[-1] + len(table))
            print(
                "derived page offsets",
                ptr,
                "last page",
                [(v - 1) % 16 + 1 for v in g["seq"]],
            )
        print(f["kind"], f["t"], "rows", f["n"], "K,V", w["equal"])
        for k, count in h["kernels"].items():
            print(" ", count, k.split("<")[0])
        if not h["total"]:
            print("No GPU events available")


def scores(root, mode):
    j = {"raw": 0, "processed": 1}[mode]
    data, _ = check_batch(root, mode)
    print(mode)
    for b, e, v in zip(
        *(events(data, k) for k in ("inputs", "choice", "valid")), strict=True
    ):
        assert not e["fused"]
        assert e["pos"] == [b["pos"][i] for i in b["take"]]
        replies = {r["name"]: r for r in events(data, "reply") if r["t"] == b["t"]}
        for uid, x, tid, valid in zip(
            b["uids"], e["rows"], v["candidate"], v["count"], strict=True
        ):
            assert x["tid"] == tid
            if not valid:
                continue
            name = next(a["name"] for a in events(data, "add") if a["uid"] == uid)
            reply = replies[name]
            token, actual = reply["targets"][-1]
            assert token == tid and abs(x["logp"][j] - actual) < 2e-5
            if x["finite"] <= 8:
                keep = [z for z in x["processed"] if z is not None]
                assert x["finite"] == len(keep)
                z = x["processed"][x["ids"].index(tid)]
                lp = -math.log(sum(math.exp(u - z) for u in keep))
                assert abs(lp - x["logp"][1]) < 2e-5
            print(
                b["t"],
                name,
                tid,
                "support",
                x["finite"],
                "logp",
                round(actual, 7),
                reply["finish"] or "",
            )


def vocabulary(data, pair):
    (v,) = events(data, "vocabulary")
    assert v["t"] == pair["t"] and len(v["changed"]) == pair["columns"]
    z = {i: (a, b) for i, a, b in v["changed"]}
    assert len(z) == len(v["changed"]) and all(
        0 <= i < 151936 and a != b for i, (a, b) in z.items()
    )
    assert max((abs(a - b) for a, b in z.values()), default=0) == pair["linf"]
    if z:
        assert list(z[v["column"]]) == v["logits"]

    # Equal logits share a common normalizer change within each run.
    # Grouping those columns is exact before floating point rounding.
    def probabilities(j):
        mass = [v["unchanged_mass"]]
        mass.extend(math.exp(x[j] - v["anchor"]) for x in z.values())
        total = math.fsum(mass)
        return [x / total for x in mass]

    a, b = probabilities(0), probabilities(1)
    tv = math.fsum(abs(x - y) for x, y in zip(a, b, strict=True)) / 2
    assert math.isclose(tv, v["fp64"]["tv"], abs_tol=5e-14)
    for mode in ("fp32", "fp64"):
        d = v[mode]
        assert math.isclose((d["positive"] + d["negative"]) / 2, d["tv"], abs_tol=1e-15)
        print(mode, "P>Q", d["positive"], "P<Q", d["negative"], "half L1", d["tv"])
    print("grouped TV", tv, "column", v["column"], v["logits"])
    assert [(x["rows"], x["row"]) for x in v["trials"]] == [(1, 0), (2, 0), (2, 1)]
    for x in v["trials"]:
        print("LM head", x)


def pairs(data, history):
    """The actual pair must be present. Equal distances to solo are insufficient."""
    targets = {
        ("solo", "n15"),
        ("n15", "n16"),
        ("n16", "changed"),
        ("n16", "split"),
        ("equal", "first"),
        ("n15", "again"),
        ("n15", "long63"),
        ("common15", "common16"),
        ("common15", "common63"),
    }
    pending = {
        (left, right, step) for left, right in targets for step in ("first", "next")
    }
    observations = {(e["name"], e["phase"]): e for e in events(data, "comparison")}
    inputs = {e["t"]: e for e in events(data, "inputs")}
    for e in events(data, "pair"):
        left, right = e["names"]
        step = e["phase"]
        key = (left, right, step)
        assert key in pending, key
        pending.remove(key)
        a, b = (observations[name, step] for name in (left, right))
        assert a["t"] < b["t"] == e["t"]
        assert e["winners"] == [x["distribution"]["winners"][1] for x in (a, b)]
        assert (
            len(e["kv"]) == 28
            and e["stages"].keys() == a["stages"].keys() == b["stages"].keys()
        )
        assert 0 <= e["columns"] <= 151936 and (e["columns"] == 0) == (e["linf"] == 0)
        if not e["columns"]:
            assert e["tv"] == 0
        if left == "solo":
            assert all(e[k] == b["distribution"][k] for k in ("linf", "tv", "winners"))
            assert e["stages"] == {k: row[0] for k, row in b["stages"].items()}
            assert e["kv"] == history[b["t"]]["maxima"]
        if step == "first":
            x, y = inputs[a["t"]], inputs[b["t"]]
            if (left, right) == ("n16", "split"):
                assert x["ids"] == y["ids"] and x["offsets"] != y["offsets"]
            if (left, right) == ("n16", "changed"):
                assert x["ids"] != y["ids"] and x["offsets"] == y["offsets"]
            if left == "solo":
                vocabulary(data, e)
        first = next((k for k, v in e["stages"].items() if v), "none")
        print(
            left,
            right,
            step,
            "first hidden difference",
            first,
            "KV max",
            max(e["kv"]),
            "different logits",
            e["columns"],
            "max",
            e["linf"],
            "TV (FP32)",
            e["tv"],
            e["winners"],
        )
    assert not pending, f"缺少直接对照 {sorted(pending)}"


def check_history(data, rows):
    """Map a named prediction to a row, then follow its entire KV history."""
    block = events(data, "init")[0]["block"]
    inputs = {e["t"]: e for e in events(data, "inputs")}
    targets = {
        t: (name, i, end)
        for t, name, _, i, _, end, *_ in rows
        if not name.startswith("A")
    }
    comps = events(data, "comparison")
    history = events(data, "history")
    assert len(comps) == len(history) == len(inputs) == len(targets)
    assert set(targets) == {e["t"] for e in comps} == {e["t"] for e in history}
    for e in comps:
        name, i, end = targets[e["t"]]
        assert (name, i) == (e["name"], e["row"]), (name, "prediction row")
        assert end == {"first": 17, "next": 18}[e["phase"]]
    for h in history:
        t = h["t"]
        name, i, end = targets[t]
        table = inputs[t]["tables"][i]
        slots = [table[j // block] * block + j % block for j in range(end)]
        assert h["slots"] == slots, (name, "history address")
        assert len(h["maxima"]) == len(h["changed"]) == 28


def changes(root, tag):
    data, rows = check_batch(root, tag)
    if tag == "neighbors":
        check_history(data, rows)
    hist = {e["t"]: e for e in events(data, "history")}
    for e in events(data, "comparison"):
        s = e["stages"]
        first = next((k for k, v in s.items() if v[0]), "equal through final norm")
        if tag == "neighbors":
            h = hist[e["t"]]
            assert (e["name"], e["phase"]) == (h["name"], h["phase"])
            if e["phase"] == "next":
                continue
            print(e["name"], "columns", e["pair"], "KV0/1", h["maxima"][:2], first)
        else:
            print(e["name"], first, s["mlp0"][0])
    for e in events(data, "isolated"):
        print(e["name"], "down_proj", e["errors"])
    if tag == "neighbors":
        pairs(data, hist)
    else:
        assert {e["name"] for e in events(data, "swap")} == {
            "VDefault",
            "VFrom63",
            "VFrom64",
        }
    for e in events(data, "swap"):
        (scores,) = [
            item["scores"]
            for x in events(data, "deliver")
            for item in x["items"]
            if item["name"] == e["name"]
        ]
        (lp,) = [v for p, u, v in scores if p == 113 and u == 913]
        assert abs(lp - e["logp"]) < 2e-5
        print(
            e["name"],
            "actual",
            lp,
            "fixed hidden",
            e["using_default"],
            "L_inf vs default",
            e["delta_default"]["linf"],
        )


if __name__ == "__main__":
    chapters = {
        "10": {"pressure": progress, "chunk": progress},
        "11": {"classify": classify, "chunk": take},
        "12": {"layer": layer},
        "13": {"together": backend, "flashinfer": backend},
        "14": {"raw": scores, "processed": scores},
        "15": {"neighbors": changes, "scores": changes},
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", choices=["all", *chapters], nargs="?", default="10")
    parser.add_argument("--case", help="只读取本章指定的一份记录")
    parser.add_argument("--root", type=Path, help="仅在指定目录下查找，不混入随书记录")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    selected = (
        chapters if args.chapter == "all" else {args.chapter: chapters[args.chapter]}
    )
    keys = sorted({name for group in selected.values() for name in group})
    if args.case is not None and args.case not in keys:
        parser.error(f"第 {args.chapter} 章可选 {'、'.join(keys)}")
    bundled = Path(__file__).resolve().parents[1] / "results/runner"
    root = (args.root or bundled).resolve()
    print("随书记录" if root == bundled.resolve() else "指定目录的本地记录", root)
    for k, group in selected.items():
        for name, fn in group.items():
            if args.case is None or args.case == name:
                print(f"第 {k} 章 · {name}")
                fn(root, name)
