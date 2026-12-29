"""Read vLLM runner traces with Python 3.10+. All checks concern these specific cases."""

import argparse
import json
import math
from pathlib import Path


def records(root, tag):
    with (root / (tag + ".txt")).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def events(data, key):
    return [e for e in data if e["event"] == key]


def check_batch(root, tag):
    """Reconstruct device input from host decisions. Single-card, no speculation."""
    data = records(root, tag)
    (config,) = events(data, "init")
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


def progress(root):
    for tag in ["pressure", "chunk"]:
        _, rows = check_batch(root, tag)
        print(
            tag, "turn request state-slot batch start:end rows first-KV candidate valid"
        )
        for t, u, s, i, p, q, left, r, kv, token, m in rows:
            print(t, u, s, i, f"{p}:{q}", f"{left}:{r}", kv, token, m)


def classify(root):
    cases = records(root, "classify")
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
    data, _ = check_batch(root, "chunk")
    for e in events(data, "inputs"):
        print(e["t"], e["offsets"], "take", e["take"])


def layer(root):
    data, _ = check_batch(root, "layer")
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


def backend(root):
    for tag in ["together", "flashinfer"]:
        data, _ = check_batch(root, tag)
        for b, g, w, f, h in zip(
            *(
                events(data, k)
                for k in ("inputs", "gather", "write", "forward", "devices")
            ),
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


def scores(root):
    for j, mode in enumerate(["raw", "processed"]):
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


def changes(root):
    for tag in ["neighbors", "scores"]:
        data, _ = check_batch(root, tag)
        hist = {e["t"]: e for e in events(data, "history")}
        for e in events(data, "comparison"):
            s = e["stages"]
            first = next((k for k, v in s.items() if v[0]), "equal through final norm")
            if tag == "neighbors":
                h = hist[e["t"]]
                assert (e["name"], e["phase"]) == (h["name"], h["phase"])
                assert len(h["maxima"]) == 28 and len(h["slots"]) == (
                    17 if e["phase"] == "first" else 18
                )
                if e["phase"] == "next":
                    continue
                print(e["name"], "columns", e["pair"], "KV0/1", h["maxima"][:2], first)
            else:
                print(e["name"], first, s["mlp0"][0])
        for e in events(data, "isolated"):
            print(e["name"], "down_proj", e["errors"])
        for e in events(data, "pair"):
            print(e["names"], e["phase"], "TV", e["tv"], e["winners"])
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
    chapters = dict(
        zip(
            map(str, range(10, 16)),
            [progress, classify, layer, backend, scores, changes],
        )
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", choices=["all", *chapters], nargs="?", default="10")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/runner",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    for k, fn in chapters.items():
        if args.chapter in (k, "all"):
            fn(args.root)
