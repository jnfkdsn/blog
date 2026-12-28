"""Offline reports, Python 3.10+. No PyTorch, weights, GPU or network required."""

import argparse
import json
from math import ceil
from statistics import mean, median
from pathlib import Path

keys = ("00", "10", "01", "11")


def get(name):
    return json.loads((root / (name + ".json")).read_text())


def vector(row, fn):
    a, b, c, d = [fn(row[k]) for k in keys]
    return [a, b, c, d, d - b - c + a]


def fmt(values):
    return " ".join(f"{v:.4f}" for v in values)


def shape():
    build = get("aot/build")
    print(build["bounds"], build["state_signature"])
    for i, line in get("aot/wrapper")["projection"]:
        print(i, line)
    for g in build["guards"]:
        print(*g)
    assert build["result"] == [sum(r) for r in build["after"]]
    print("export, build ms", build["export_ms"], build["build_ms"])
    pkg = get("aot/load")
    print("load, first ms", pkg["load_ms"], pkg["first_ms"])
    for row in pkg["rows"].values():
        print("package", row)
    d = get("trt/context")
    for row in d["cases"]:
        lo, opt, hi = d["profiles"][row["profile"]]
        n = row["n"]
        assert (lo[0] <= n <= hi[0]) == row["inside"]
        if row["inside"]:
            assert row["accepted"] and row["shape"] == [n, 1024]
        else:
            assert "ms" not in row
        print("context", row)


def crossing():
    data = get("crossing/crossing")
    for k, trace in data["traces"].items():
        copies = [y for x, y in trace if x.startswith("Memcpy")]
        expected = {"scores": [32768, 16384], "winners": [32768, 32], "rounded": [32768, 8192]}
        assert copies == expected.get(k, [])
        print(k, copies, "median us", median(row[k] for row in data["us"]))
    for k in ["device_fp32", "cpu", "bf16"]:
        d = data[k]
        print(
            k,
            "top",
            d["winners"],
            "sufficient margin",
            [gap > 2 * e for gap, e in zip(data["gap"], d["max_error"], strict=True)],
        )
    print(data["stress"]["host"])
    for name, trace in get("crossing/copies").items():
        for event in trace:
            if "aten::copy_" in event["stack"]:
                print(name, event["stack"], event["external"], event["correlation"])
    for row in get("crossing/follow")["rows"]:
        print(row)


def check_step(r, trace):
    offsets = [0]
    slots = []
    pos = []
    for i, k in enumerate(r["order"]):
        n = r["scheduled"][k]
        offsets.append(offsets[-1] + n)
        for t in range(r["lengths"][i] - n, r["lengths"][i]):
            slots.append(16 * r["tables"][i][t // 16] + t % 16)
            pos.append(t)
    assert r["starts"] == offsets and r["slots"] == slots and pos == r["positions"]
    assert r["take"] == [n - 1 for n in offsets[1:]]
    assert r["actual"] == r["n"] == len(r["ids"]) == len(pos)
    assert r["body"][0] == r["query"][0] >= r["actual"]
    assert r["project"][0] == r["output"][0] == len(r["take"])
    assert len(set(slots)) == len(slots)
    assert [r["answer"][k][-1] for k in r["order"]] == r["greedy"]
    assert trace["grids"]["reshape_and_cache"] == [[len(pos), 1, 1]] * r["layers"]
    assert trace["total"].get("unknown", 0) == 0
    if r["mode"] == "PIECEWISE":
        assert len(trace["graph_sizes"]) == trace["regions"]["body"]["cudaGraphLaunch"]
        assert sum(trace["graph_sizes"]) == trace["total"]["from_graph"]
    print(r["mode"], r["order"], r["take"], r["greedy"], r["body"][0], len(slots), trace["total"])


def steps():
    structure = get("engine/structure")
    print("subgraphs", len(structure["parts"]), "artifacts", len(structure["artifacts"]))
    assert [r["layers"] for r in structure["parts"] if r["attention"]] == [
        [str(i)] for i in range(28)
    ]
    for path in ("engine", "again", "base"):
        data = get(path + ("/eager" if path == "base" else "/steps"))
        traces = get(path + "/trace")
        for d in data.get("replay_difference", []):
            assert not any(d[k]["changed"] for k in ("hidden", "logits", "kv"))
        for name in ("eager", "ordinary", "replay"):
            if name not in data:
                continue
            a, b = data[name]
            assert b["ids"][0] == a["answer"]["A"][0] and b["positions"][0] == a["lengths"][0]
            for i, row in enumerate([a, b]):
                check_step(row, traces[name + "-" + str(i)])
        for i in range(2):
            if "timings" not in data:
                continue
            pairs = [(r["ordinary"][i], r["replay"][i]) for r in data["timings"]]
            delta = [x - y for x, y in pairs]
            print(
                path,
                i,
                "ordinary/replay median, paired median/mean, wins",
                fmt(
                    [
                        *map(median, zip(*pairs)),
                        median(delta),
                        mean(delta),
                        sum(v > 0 for v in delta),
                    ]
                ),
            )
    for d in get("engine/vs_eager"):
        print("vs eager", d["tv"], d["kv"])
        assert sum(m["kv_changed"] for m in d["by_request"].values()) == d["kv"]["changed"]
        for name, values in d["by_request"].items():
            assert sum(values["per_layer"]) == values["kv_changed"]
            print(name, values["kv_changed"], "KV changes. TV", values["tv"])


def fixed():
    for path in ("coarse", "fine"):
        d = get(path + "/startup")
        print(
            path, d["counters"]["num_cudagraph_captured"], d["init_ms"], d["alloc"], d["reserved"]
        )
    for path in ("matrix", "matrix2"):
        data = get(path + "/fixed")
        traces = get(path + "/trace")
        for label, rs in data["rows"].items():
            n = data["cases"][label][0]
            for r in rs:
                assert set(r) == set(keys)
                for k, t in r.items():
                    batch, m, q, mode = t["plan"]
                    assert q == sum(batch.values()) == n - t["hit"] and mode == "PIECEWISE"
                    assert t["hit"] == int(k[0]) * 16
                    grid = data["coarse" if k[1] == "1" else "fine"]
                    assert m == min(b for b in grid if b >= q)
                    if label + "-" + k in traces:
                        d = traces[label + "-" + k]
                        assert d["grids"]["reshape_and_cache"] == [[q, 1, 1]] * 28
                        assert d["grids"]["embedding_mean"] == [[m, 1, 1]]
                        assert len(d["graph_sizes"]) == 29
            print(path, label, "00 10 01 11 I")
            for what, fn in [
                ("valid", lambda r: r["plan"][2]),
                ("body", lambda r: r["plan"][1]),
                ("peak B", lambda r: r["peak"]),
                ("ms", lambda r: r["ms"]),
            ]:
                z = [vector(r, fn) for r in rs]
                print(what, fmt(map(mean, zip(*z))))
                if what == "ms":
                    block = [mean(v[-1] for v in z[i : i + 4]) for i in range(0, len(z), 4)]
                    print("block interactions", fmt(block))
    checks = get("state/state")["checks"]
    for label in ("same", "cross", "all", "tail", "client8"):
        for key, t in checks[label].items():
            a, b = t["difference"]
            different = [sum(a[c]["by_position"]) for c in ("page", "suffix")]
            assert sum(different) == a["kv"]["changed"]
            print(label, key, t["tokens"], *different, fmt([a["tv"][0], b["tv"][0]]))
            if label == "client8":
                print("first scores", sorted(a["top"][:2]), "next inputs", t["tokens"][0])
            if label != "client8":
                assert t["tokens"] == checks[label]["00"]["tokens"]
    assert all(
        not t["kv"]["changed"] and not t["logits"]["changed"] for t in checks["cancel"]["vs_warm"]
    )
    print("cancel vs warm", [r["kv"] for r in checks["cancel"]["vs_warm"]])


def service():
    for path in ("matrix", "matrix2"):
        data = get(path + "/service")
        for mode, rs in data["runs"].items():
            work = data["work"][mode.split("_")[0]]
            print(
                path,
                mode,
                "per run mean steps/valid/body, incomplete, pooled p50/p90 admission TTFT ITL end ms",
            )
            for key in keys:
                metrics = [[], [], [], []]
                step = []
                missing = 0
                for row in rs:
                    run = row[key]
                    assert len(run["requests"]) == len(work)
                    total = body = 0
                    submitted = {name: [] for name in run["requests"]}
                    for begin, end, batch, m, q, tag in run["steps"]:
                        assert q == sum(batch.values()) <= m and begin <= end
                        assert tag == "PIECEWISE"
                        for name, qty in batch.items():
                            submitted[name].append((begin, end, qty))
                        total += q
                        body += m
                    step.append([len(run["steps"]), total, body])
                    for i, (arrival, n, client, count) in enumerate(work):
                        d = run["requests"][str(i)]
                        e = d["emitted"]
                        if not d["done"] or len(e) != count:
                            missing += 1
                            continue
                        trace = submitted[str(i)]
                        assert arrival <= d["enter"] <= trace[0][0] <= e[0]
                        assert [end for _, end, _ in trace] == e
                        assert [m for _, _, m in trace] == [n - d["hit"]] + [1] * (count - 1)
                        assert d["hit"] == int(key[0]) * 16
                        assert len(d["tokens"]) == count
                        if mode.endswith("_fixed"):
                            assert d["tokens"] == [220] * count
                        metrics[0].append(d["enter"] - arrival)
                        metrics[1].append(e[0] - arrival)
                        metrics[2].extend(b - a for a, b in zip(e, e[1:]))
                        metrics[3].append(e[-1] - arrival)
                print(
                    key,
                    *(mean(col) for col in zip(*step)),
                    missing,
                    fmt(
                        x
                        for group in metrics
                        for x in (median(group), sorted(group)[ceil(0.9 * len(group)) - 1])
                    ),
                )
            print(
                "runs with different continuations",
                sum(
                    any(
                        len({tuple(r[k]["requests"][str(i)]["tokens"]) for k in keys}) > 1
                        for i in range(len(work))
                    )
                    for r in rs
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "part", choices=["21", "22", "23", "24", "service", "all"], nargs="?", default="all"
    )
    parser.add_argument(
        "--dir", type=Path, default=Path(__file__).resolve().parents[1] / "results/deploy"
    )
    args = parser.parse_args()
    root = args.dir
    for name, run in zip(
        ["21", "22", "23", "24", "service"], [shape, crossing, steps, fixed, service]
    ):
        if args.part in ("all", name):
            run()
