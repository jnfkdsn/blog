"""Offline reports, Python 3.10+. No PyTorch, weights, GPU or network required."""

import argparse
import json
from math import ceil
from statistics import mean, median
from pathlib import Path

if not __debug__:
    raise RuntimeError("Record validation requires assertions. Run Python without -O.")

keys = ("00", "10", "01", "11")


def get(name):
    return json.loads((root / (name + ".json")).read_text())


def vector(row, fn):
    a, b, c, d = [fn(row[k]) for k in keys]
    return [a, b, c, d, d - b - c + a]


def fmt(values):
    return " ".join(f"{v:.4f}" for v in values)


def projection(n):
    # head.inputs cycles through the selected rows of A/B, then A/C.
    engine = get("engine/steps")["replay"]
    ids = [token for step in engine for token in step["greedy"]]
    assert len(ids) == 4
    return [ids[i % 4] for i in range(n)]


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
    assert set(pkg["rows"]) == {"2", "4", "7", "8"}
    for n, row in pkg["rows"].items():
        assert row["tokens"] == projection(int(n))
        print("package", row)
    d = get("trt/context")
    assert [(x["profile"], x["n"]) for x in d["cases"]] == [
        (0, 4),
        (0, 7),
        (1, 7),
        (1, 12),
        (1, 13),
        (0, 1),
    ]
    for row in d["cases"]:
        lo, opt, hi = d["profiles"][row["profile"]]
        n = row["n"]
        assert (lo[0] <= n <= hi[0]) == row["inside"]
        if row["inside"]:
            assert row["accepted"] and row["shape"] == [n, 1024]
            assert row["tokens"] == projection(n)
        else:
            assert "ms" not in row and "tokens" not in row
        print("context", row)


def crossing():
    data = get("crossing/crossing")
    assert {"scores", "winners", "rounded"} <= data["traces"].keys()
    for k, trace in data["traces"].items():
        copies = [y for x, y in trace if x.startswith("Memcpy")]
        expected = {"scores": [32768, 16384], "winners": [32768, 32], "rounded": [32768, 8192]}
        assert copies == expected.get(k, [])
        directions = [x.split()[1] for x, _ in trace if x.startswith("Memcpy")]
        assert directions == (["DtoH", "HtoD"] if k in expected else [])
        print(k, copies, "median us", median(row[k] for row in data["us"]))
    for k in ["device_fp32", "cpu", "bf16"]:
        d = data[k]
        assert d["winners"] == projection(4)
        print(
            k,
            "top",
            d["winners"],
            "sufficient margin",
            [gap > 2 * e for gap, e in zip(data["gap"], d["max_error"], strict=True)],
        )
    stress = data["stress"]
    ids = list(range(1021)) + [6602, 26081, 12095]
    lo, hi = stress["indices"]
    assert 0 <= lo < hi < len(ids)
    for k in ("reference", "gpu", "host"):
        raw, rounded = stress[k]["raw"], stress[k]["rounded"]
        assert raw["pair"][0] < raw["pair"][1] and raw["winner"] == hi
        assert rounded["pair"][0] == rounded["pair"][1] and rounded["winner"] == lo
    print(stress["host"])
    for name, trace in get("crossing/copies").items():
        for event in trace:
            if "aten::copy_" in event["stack"]:
                print(name, event["stack"], event["external"], event["correlation"])
    for token, row in zip([ids[hi], ids[lo]], get("crossing/follow")["rows"], strict=True):
        assert row["input"] == token
        assert row["first"] == {"A": [token], "B": [projection(4)[1]]}
        assert row["masked"] == {"A": [token, token], "C": [projection(4)[3]]}
        assert len(row["before_mask"]) == len(row["tv"]) == 2
        assert row["before_mask"][1] == projection(4)[3] and row["tv"][1] == 0
        if token == ids[hi]:
            assert row["before_mask"] == projection(4)[2:] and row["tv"][0] == 0
        else:
            assert row["before_mask"][0] != projection(4)[2] and 0 < row["tv"][0] <= 1
        print(row)


def check_trace(trace, q, m, graphs, compiled=True):
    grids, total, regions = trace["grids"], trace["total"], trace["regions"]
    assert not total.get("unknown")
    assert total["kernel"] == sum(r.get("kernel", 0) for r in regions.values())
    assert grids["reshape_and_cache"] == [[q, 1, 1]] * 28
    assert total["cache"] == total["flash"] == len(grids["flash_fwd"]) == 28
    if compiled:
        assert grids["embedding_mean"] == [[m, 1, 1]]
    sizes, ids = trace["graph_sizes"], trace["graph_ids"]
    assert len(sizes) == len(set(ids)) == len(ids) == graphs
    assert graphs == sum(r.get("cudaGraphLaunch", 0) for r in regions.values())
    assert sum(sizes) == total.get("from_graph", 0) <= total["kernel"]
    reductions = trace["splitK_ids"]
    assert len(reductions) == total.get("splitK", 0) == len(grids.get("splitKreduce_kernel", []))
    if graphs:
        assert set(reductions) <= set(ids), "Split-K outside the captured segments"
        assert all(reductions.count(k) < n for k, n in zip(ids, sizes, strict=True))


def compare_launches(traces, left, right, graph_only):
    def size(k):
        t = traces[k]
        assert len(t["streams"]) == 1
        return sum(without_reductions(t)) if graph_only else t["total"]["kernel"]

    c = traces[right]["comparison"]
    assert c["reference"] == left and c["graph_without_reductions"] == graph_only
    assert c["sizes"] == [size(left), size(right)] and size(left) == size(right)
    assert 0 <= c["name_changes"] <= c["launch_changes"] <= size(left)
    print(right, c)


def check_step(r, trace, name, sizes):
    # This run disables prefix sharing. An append must also avoid all live old pages.
    pages = [p for table in r["tables"] for p in table]
    assert [len(t) for t in r["tables"]] == [ceil(n / 16) for n in r["lengths"]]
    assert len(pages) == len(set(pages)), ("overlapping live pages", r["tables"])
    assert all(0 < page < r["cache"][1] for page in pages)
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
    assert set(r["scheduled"]) == set(r["order"]) == set(r["answer"])
    assert r["take"] == [n - 1 for n in offsets[1:]]
    assert r["actual"] == r["n"] == len(r["ids"]) == len(pos)
    assert r["body"][0] == r["query"][0] >= r["actual"]
    assert r["project"][0] == r["output"][0] == len(r["take"])
    assert len(set(slots)) == len(slots)
    assert [r["answer"][k][-1] for k in r["order"]] == r["greedy"]
    assert r["layers"] == 28
    assert r["mode"] == ("PIECEWISE" if name == "replay" else "NONE")
    m = len(pos) if name == "eager" else bucket(sizes, len(pos))
    assert r["body"] == [m, 2048] and r["query"] == [m, 16, 128]
    check_trace(trace, len(pos), m, 29 if name == "replay" else 0, name != "eager")
    print(r["mode"], r["order"], r["take"], r["greedy"], r["body"][0], len(slots), trace["total"])


def steps():
    structure = get("engine/structure")
    print("subgraphs", len(structure["parts"]), "artifacts", len(structure["artifacts"]))
    assert [r["layers"] for r in structure["parts"] if r["attention"]] == [
        [str(i)] for i in range(28)
    ]
    assert len(structure["parts"]) == 57 and len(structure["artifacts"]) == 29
    example = get("engine/steps")
    prompts, reference = example["prompts"], example["replay"]
    fields = ("order", "scheduled", "starts", "lengths", "positions", "ids", "take")
    for path in ("engine", "again", "base"):
        data = get(path + ("/eager" if path == "base" else "/steps"))
        traces = get(path + "/trace")
        assert not data["env"]["prefix"] and data["env"]["block"] == 16
        assert data["prompts"] == prompts
        names = ["eager"] if path == "base" else ["ordinary", "replay"]
        assert set(traces) == {f"{name}-{i}" for name in names for i in (0, 1)}
        if path != "base":
            assert data["env"]["counters"]["num_cudagraph_captured"] == 29 * len(
                data["env"]["sizes"]
            )
            assert len(data["replay_difference"]) == 2 and len(data["timings"]) == 20
            for d in data["replay_difference"]:
                assert not any(d[k]["changed"] for k in ("hidden", "logits", "kv"))
                assert not d["kv_layers"] and not any(d["tv"])
        for name in names:
            a, b = data[name]
            assert a["order"] == ["A", "B"] and b["order"] == ["A", "C"]
            assert a["ids"] == prompts["A"] + prompts["B"]
            assert b["ids"] == a["answer"]["A"] + prompts["C"]
            assert b["answer"]["A"][:-1] == a["answer"]["A"]
            assert a["lengths"] == [len(prompts["A"]), len(prompts["B"])]
            assert a["scheduled"] == {k: len(prompts[k]) for k in ("A", "B")}
            assert b["scheduled"] == {"A": 1, "C": len(prompts["C"])}
            assert b["tables"][0][: len(a["tables"][0])] == a["tables"][0]
            assert b["lengths"] == [a["lengths"][0] + 1, len(prompts["C"])]
            for i, row in enumerate([a, b]):
                for field in fields:
                    assert row[field] == reference[i][field], (path, name, i, field)
                if name == "ordinary":
                    assert row["answer"] == data["replay"][i]["answer"]
                check_step(row, traces[f"{name}-{i}"], name, data["env"]["sizes"])
        for i in range(2):
            if "timings" not in data:
                continue
            compare_launches(traces, f"ordinary-{i}", f"replay-{i}", False)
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
    for d, row in zip(get("engine/vs_eager"), reference, strict=True):
        assert set(d["by_request"]) == set(row["order"])
        print("vs eager", d["tv"], d["kv"])
        assert sum(m["kv_changed"] for m in d["by_request"].values()) == d["kv"]["changed"]
        kv, _, _, heads, width = row["cache"]
        for name, length, tv in zip(row["order"], row["lengths"], d["tv"], strict=True):
            values = d["by_request"][name]
            assert values["positions"] == length and values["tv"] == tv
            assert len(values["per_layer"]) == row["layers"]
            assert all(0 <= v <= length * kv * heads * width for v in values["per_layer"])
            assert sum(values["per_layer"]) == values["kv_changed"]
            print(name, values["kv_changed"], "KV changes. TV", values["tv"])


def bucket(grid, q):
    return min(b for b in grid if b >= q)


def grids(data):
    fine, coarse = data["fine"], data["coarse"]
    assert fine == sorted(set(fine)) == data["env"]["sizes"]
    assert coarse == sorted(set(coarse)) and set(coarse) <= set(fine)
    return {k: coarse if k[1] == "1" else fine for k in keys}


def without_reductions(t):
    return [
        n - t["splitK_ids"].count(g) for n, g in zip(t["graph_sizes"], t["graph_ids"], strict=True)
    ]


def fixed():
    for path in ("coarse", "fine"):
        d = get(path + "/startup")
        print(
            path, d["counters"]["num_cudagraph_captured"], d["init_ms"], d["alloc"], d["reserved"]
        )
        assert d["counters"]["num_cudagraph_captured"] == 29 * len(d["sizes"])
        assert d["sizes"] == get("matrix/fixed")[path]
    first = get("matrix/fixed")
    observations = get("state/state")
    state(first, observations)
    for path in ("matrix", "matrix2"):
        data = get(path + "/fixed")
        traces = get(path + "/trace")
        grid = grids(data)
        assert grid == grids(first) and data["cases"] == first["cases"]
        assert set(data["rows"]) == set(data["cases"]) == {"same", "cross", "all", "tail"}
        assert set(traces) == {f"{label}-{k}" for label in ("same", "cross") for k in keys}
        for label, rs in data["rows"].items():
            n = data["cases"][label][0]
            assert len(rs) == 12
            for i in range(0, len(rs), 4):
                for column in zip(*(r.keys() for r in rs[i : i + 4]), strict=True):
                    assert set(column) == set(keys), "unbalanced order in block"
            for j, r in enumerate(rs):
                assert set(r) == set(keys)
                for k, t in r.items():
                    q = n - t["hit"]
                    assert t["hit"] == int(k[0]) * 16
                    assert t["plan"] == [{"X": q}, bucket(grid[k], q), q, "PIECEWISE"]
                    expected = observations["checks"][label][k]["tokens"]
                    assert t["output"] == expected, (path, label, j, k, t["output"], expected)
            print(path, label, "00 10 01 11 I")
            if label in ("same", "cross"):
                activities = {k: traces[f"{label}-{k}"] for k in keys}
                for k, d in activities.items():
                    _, m, q, _ = rs[0][k]["plan"]
                    check_trace(d, q, m, 29)
                    if d["splitK_ids"]:
                        parts = [d["graph_ids"].index(v) + 1 for v in d["splitK_ids"]]
                        print(k, "Split-K in graph launches (1-based)", parts)
                for before, after in (("00", "10"), ("01", "11")):
                    if without_reductions(activities[before]) != without_reductions(
                        activities[after]
                    ):
                        raise ValueError(
                            f"{label} {before}/{after}: other graph counts also changed"
                        )
                    if label == "cross":
                        compare_launches(traces, f"{label}-{before}", f"{label}-{after}", True)
                print("kernels", *vector(activities, lambda d: d["total"]["kernel"]))
                print("Split-K", *vector(activities, lambda d: len(d["splitK_ids"])))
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
                    diff = [v[3] - v[1] for v in z]
                    print(
                        "11 - 10 ms, mean/median",
                        fmt([mean(diff), median(diff)]),
                        "fine faster",
                        sum(x > 0 for x in diff),
                        "/",
                        len(diff),
                    )
                    print(
                        "block differences",
                        fmt(mean(diff[i : i + 4]) for i in range(0, len(diff), 4)),
                    )


def check_origin(t, key, n, grid, name="X"):
    origin = t["origin"]
    seed = origin["seed"]
    built = int(key.removeprefix("seed").removesuffix("pad")) if key.startswith("seed") else 32
    assert seed["plan"] == [{"seed": built}, bucket(grid["00"], built), built, "PIECEWISE"]
    assert seed["hit"] == 0
    policy = "11" if key.startswith("seed") else key
    hit = int(policy[0]) * 16
    assert origin["hit"] == hit
    if hit:
        assert origin["page"] == seed["page"] and origin["changed"] == 0
    q = n - hit
    sizes = [1, 64, 128, 256] if key == "seed44pad" else grid[policy]
    assert t["plan"] == [
        [{name: q}, bucket(sizes, q), q, "PIECEWISE"],
        [{name: 1}, 1, 1, "PIECEWISE"],
    ], (key, t["plan"])


def state(data, record):
    checks = record["checks"]
    if record["failures"]:
        raise ValueError(
            f"Inspect saved continuations before comparing successors: {record['failures']}"
        )
    grid = grids(data)
    cases = record["cases"]
    assert all(cases[k] == case for k, case in data["cases"].items())
    assert record["env"]["sizes"] == data["fine"]
    for path in ("matrix", "matrix2"):
        assert cases["client8"] == get(path + "/service")["work"]["cluster"][8][1:3]
    for label, (n, client) in cases.items():
        group = checks[label]
        required = set(keys)
        if label in ("same", "cross", "client8"):
            required.update(["seed28", "seed44", "seed60", "seed44pad"])
        assert group.keys() >= required
        for key, t in group.items():
            check_origin(t, key, n, grid)
            a, b = t["difference"]
            for i, d in enumerate((a, b)):
                for region, length in (("page", 16), ("suffix", n + i - 16)):
                    counts = d[region]
                    assert len(counts["by_layer"]) == 28 and len(counts["by_position"]) == length
                    assert sum(counts["by_layer"]) == sum(counts["by_position"])
                assert (
                    sum(sum(d[c]["by_position"]) for c in ("page", "suffix")) == d["kv"]["changed"]
                )
            different = [sum(a[c]["by_position"]) for c in ("page", "suffix")]
            print(label, key, t["tokens"], *different, fmt([a["tv"][0], b["tv"][0]]))
            if label == "client8":
                print("first scores", sorted(a["top"][:2]), "next input", t["tokens"][0])
            if label in data["cases"]:
                assert t["tokens"] == group["00"]["tokens"]
    cancelled = checks["cancel"]
    check_origin(cancelled, "11", cases["cross"][0], grid, "new")
    assert cancelled["tokens"] == checks["cross"]["11"]["tokens"]
    assert len(cancelled["vs_warm"]) == 2
    assert all(not t["kv"]["changed"] and not t["logits"]["changed"] for t in cancelled["vs_warm"])
    print("cancel vs warm", [r["kv"] for r in cancelled["vs_warm"]])


def service():
    for path in ("matrix", "matrix2"):
        data = get(path + "/service")
        grid = grids(get(path + "/fixed"))
        assert data["work"] == get("matrix/service")["work"]
        assert data["runs"].keys() == {
            a + b for a in ("cluster", "spaced") for b in ("_free", "_fixed")
        }
        for mode, rs in data["runs"].items():
            work = data["work"][mode.split("_")[0]]
            assert work and len(rs) == (4 if mode.endswith("_fixed") else 2)
            assert all(set(r) == set(keys) for r in rs)
            print(
                path,
                mode,
                "per run mean steps/valid/body, incomplete, pooled p50/p90 admission TTFT ITL end ms",
            )
            for key in keys:
                metrics = [[], [], [], []]
                step = []
                missing = 0
                admissions = []
                for j, row in enumerate(rs):
                    run = row[key]
                    assert len(run["requests"]) == len(work)
                    total = body = 0
                    submitted = {name: [] for name in run["requests"]}
                    previous = 0
                    for begin, end, batch, m, q, tag in run["steps"]:
                        assert q == sum(batch.values()) > 0 and previous <= begin <= end
                        assert tag == "PIECEWISE"
                        assert m == bucket(grid[key], q), (path, mode, key, q, m)
                        previous = end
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
                        admissions.append((d["enter"] - arrival, j, i))
                        metrics[0].append(d["enter"] - arrival)
                        metrics[1].append(e[0] - arrival)
                        metrics[2].extend(b - a for a, b in zip(e, e[1:]))
                        metrics[3].append(e[-1] - arrival)
                assert not missing, (path, mode, key, "incomplete requests", missing)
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
                wait, trial, request = max(admissions)
                print("longest admission wait ms, run, request", round(wait, 4), trial, request)
            if mode.endswith("_free"):
                for j, row in enumerate(rs):
                    for i, (_, n, client, _) in enumerate(work):
                        seq = {k: row[k]["requests"][str(i)]["tokens"] for k in keys}
                        if len({tuple(v) for v in seq.values()}) > 1:
                            print("run", j, "request", i, "length", n, "client", client, seq)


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
