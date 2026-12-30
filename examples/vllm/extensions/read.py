"""Replay the fixed extension experiments with Python's standard library."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "results/extensions"


def loading(get):
    p, h, n, c, w, f, t = map(
        get, ["prepare", "hf", "native", "packed", "wrong", "missing", "transfer"]
    )
    assert c["arch"] == "GroupedQwen" and c["restored"] == h["layers"] == 28
    assert t["keys"] - 2 * h["layers"] == p["keys"] == 255 and t["equal"]
    assert n["parameters"] == c["parameters"] == 226 and not c["bad"]
    assert f["error"] == "ValueError" and "qkv_proj.weight.k" in f["message"]
    assert w["bad"] == ["model.layers.0.self_attn." + z + "_proj.weight" for z in "kv"]
    checks = [*"qkv", *map(str, range(28)), "hidden", "logits"]
    assert set(c["native"]) == set(checks)
    assert all(c["native"][z] == dict(peak=0, rel=0) for z in checks)
    assert n["winner"] == c["winner"] and c["reference"] == n["reference"]
    changed = [i for i in checks if w["native"][i]["peak"] > 0]
    assert changed[:2] == ["k", "v"]
    print("33　K1 的行号", (4 + 2) * 128, "→", (16 + 1) * 128)
    print(
        "分片",
        p["sizes"],
        "单层复制中位数 ms",
        *(round(median(t[k + "_ms"]), 3) for k in ("one", "three")),
    )
    print(
        len(checks),
        "处一致。首选",
        n["winner"],
        "交换后",
        w["winner"],
        "首个偏差",
        changed[0],
    )
    print("独立实现的末行相对误差", round(n["reference"]["logits"]["rel"], 6))


def pooling(get):
    for tag in ("embed", "mean", "score"):
        d = get(tag)
        frames = d["frames"]
        entries = d["split"]
        assert len(d["tokens"]) == len(entries)
        lengths = [0] * len(entries)
        for f in frames:
            for row in f:
                lengths[row["uid"]] += len(row["ids"])
        seen = [0] * len(entries)
        for i, f in enumerate(frames):
            cursor = 0
            out = []
            for row in f:
                j = row["uid"]
                assert row["n"] == len(row["ids"]) and seen[j] == row["start"]
                cursor += row["n"]
                seen[j] += row["n"]
                assert cursor - 1 == row["end"]
                assert row["done"] == (seen[j] == lengths[j])
                if tag == "score":
                    if row["done"]:
                        assert row["raw_score"] == entries[j]["actual"]
                    out.append(row["raw_score"] if row["done"] else None)
                elif row["done"]:
                    assert row["width"] == 1024
            if tag == "score" and i < d["batches"]:
                print("34　末行", [r["end"] for r in f], "复制", out)
        batch = entries[: len(d["values"])]
        assert sorted(s["index"] for s in batch) == list(range(len(batch)))
        assert all(s["api_error"] == 0 for s in batch)
        for j, s in enumerate(batch):
            # Crosscheck against the actual text captured during each solo call.
            assert d["tokens"][j] == d["tokens"][len(batch) + s["index"]]
        if tag == "score":
            assert d["pair"]["ids"] == [2152, 9693] and d["pair"]["peak"] == 0
            for s in entries:
                no, yes, diff = s["logits"]
                assert abs(yes - no - diff) < 1e-4
                assert math.isclose(
                    1 / (1 + math.exp(no - yes)), s["actual"], rel_tol=1e-4
                )
            assert all(d["values"][s["index"]] == s["actual"] for s in batch)
        else:
            q, b, c = d["values"]
            assert all(
                len(v) == 1024 and abs(math.hypot(*v) - 1) < 1e-5 for v in (q, b, c)
            )
            assert all(s["manual"] < 1e-5 for s in entries)
            sims = [math.fsum(x * y for x, y in zip(q, v, strict=True)) for v in (b, c)]
            print(
                "34　",
                tag,
                "相似度",
                *[round(y, 5) for y in sims],
                "独算最大差",
                max(d["solo"]),
            )


def media(get):
    d = get("vision")
    t = d["cases"]
    assert d["layout"]["cache_hit_alignment_tokens"] == 64
    observed = {}
    for tag, o in t.items():
        w, h = o["size"]
        cols, rows = w // 32, h // 32
        assert o["placeholder"] == [544, cols * rows] and o["length"] == 689
        if o["enc"]:
            assert o["grid"] == [[1, h // 16, w // 16]] and o["pixels"] == [256, 1536]
            assert o["enc"][0]["shape"] == [64, 1024]
        start = o["hit"]
        count = 0
        for p, c in zip(o["plans"], o["chunks"], strict=True):
            assert start == p["start"] == c["first"] and p["n"] == c["length"]
            end = start + p["n"]
            n = max(0, min(608, end) - max(start, 544))
            assert n == c["selected"] == sum(c["parts"])
            assert len(p["media"]) == c["scheduled"]
            assert p["budget"] - p["left"] == 64 * c["scheduled"]
            count += c["scheduled"]
            if n:
                key = (o["identity"], max(start, 544), n)
                assert observed.setdefault(key, c["rows"]) == c["rows"]
            assert {str(start), str(end - 1)} <= set(c["axes"])
            for k, actual in c["axes"].items():
                j = int(k)
                if j < 544:
                    coord = [j] * 3
                elif j >= 608:
                    coord = [j - 64 + max(cols, rows)] * 3
                else:
                    y, x = divmod(j - 544, cols)
                    coord = [544, 544 + y, 544 + x]
                assert actual == coord
            start = end
        assert start == o["length"] and count == len(o["enc"])
        print(
            "35　",
            tag,
            "预处理命中",
            o["pre"][1],
            "编码",
            count,
            "跳过",
            o["hit"],
            "特征行",
            [c["selected"] for c in o["chunks"]],
        )
    assert t["text"]["identity"] == t["first"]["identity"] != t["pixels"]["identity"]
    assert t["tail"]["tail"] == t["full_tail"]["tail"] and t["full_tail"]["hit"] == 0
    assert t["tail"]["hit"] == t["cold_tail"]["hit"] == 576 and t["again"]["hit"] == 640
    assert not t["tail"]["enc"] and t["cold_tail"]["enc"]
    assert t["cold_tail"]["pre"] == [1, 1] and t["pixels"]["pre"] == [1, 0]
    assert t["text"]["hit"] == t["pixels"]["hit"] == 0
    assert not t["text"]["enc"] and t["pixels"]["enc"]
    assert t["first"]["enc"][0]["digest"] != t["pixels"]["enc"][0]["digest"]
    print("同输入对照及换图 TV", d["tv"])


def adapters(get):
    e, g = get("lora")["cases"], get("lora_graph")["cases"]
    solos = {
        (z["keys"][0], z["lengths"][0]): z["outputs"][0]
        for k, z in e.items()
        if k in {"base", "a", "b", "c", "solo7", "solo17"}
    }
    assert set(e) == set(g)
    for cases in (e, g):
        assert cases["a"]["hit"] == cases["b"]["hit"] == [0]
        assert cases["again"]["hit"] == cases["back"]["hit"] == [32]
        assert 22 not in cases["c"]["steps"][0]["gpu"]
        assert 22 in cases["c"]["steps"][0]["cpu"]
        assert 22 in cases["back"]["steps"][0]["gpu"]
        owners = {}
        for label, z in cases.items():
            assert z["outputs"] == [
                solos[pair] for pair in zip(z["keys"], z["lengths"], strict=True)
            ]
            bindings = {}
            for i, s in enumerate(z["steps"]):
                ids = s["head"]
                assert s["tokens"] == [
                    k for k, n in zip(ids, s["lengths"], strict=True) for _ in range(n)
                ]
                assert s["n"] == len(s["tokens"])
                if label != "limit":
                    for slot, key in zip(s["slots"], ids, strict=True):
                        assert bindings.setdefault(slot, key) == key
                rounds = [
                    sum(key in old["head"] for old in z["steps"][:i]) for key in ids
                ]
                assert rounds == s["rounds"] and len(s["match"]) == len(ids)
                if cases is g:
                    # Compare every available opposite-adapter reference, not
                    # just the two argmax tokens. Match by ID, length and step.
                    for key, a, b in zip(ids, s["match"], s["other"], strict=True):
                        length = z["lengths"][z["keys"].index(key)]
                        if key in (0, 22) and length == 33:
                            assert b is not None and a["rel"] < b["rel"]
                if label in ("mixed", "reverse"):
                    assert ids == z["keys"]
                    for key, a, b in zip(ids, s["match"], s["other"], strict=True):
                        if key in (0, 22):
                            assert a["rel"] < b["rel"]
                            if cases is g and i == 1:
                                print(
                                    "36　",
                                    label,
                                    "适配器",
                                    key,
                                    "自己的参照",
                                    round(a["rel"], 5),
                                    "互换",
                                    round(b["rel"], 5),
                                )
                active = set(ids) - {0}
                assert active <= set(s["gpu"]) and len(active) <= 2
                assert s["active"] == (len(set(ids)) if active else 0)
                if cases is e:
                    assert not s["replays"] and s["check"]["rel"] < 0.01
                else:
                    assert s["case"] == s["active"] and s["capacity"] >= s["n"]
                    if s["mode"] == "FULL":
                        [graph] = s["replays"]
                        spec = s["capacity"], s["case"]
                        assert owners.setdefault(graph, spec) == spec
                    else:
                        assert s["mode"] == "NONE" and not s["replays"]
            if cases is g:
                step = z["steps"][-1]
                print(
                    "36　",
                    label,
                    "命中",
                    z["hit"],
                    "末轮行",
                    step["head"],
                    "权重槽",
                    step["gpu"],
                    "规格",
                    step["capacity"],
                    step["case"],
                    "重放",
                    step["replays"],
                )
        assert set(cases["limit"]["steps"][0]["head"]) == {0, 11, 22}
        assert cases["limit"]["steps"][-1]["head"] == [33]
    assert e["length"]["steps"][0]["head"] == [0, 22, 11]
    for tag in ["a", "b", "c"]:
        step = e[tag]["steps"][0]
        u, v, w = step["changed"]
        assert u > 0 and v == w == 0 and step["ignored"]["rel"] > step["check"]["rel"]

    def replay(tag):
        [n] = g[tag]["steps"][1]["replays"]
        return n

    assert replay("a") == replay("b") == replay("c") != replay("base")
    assert replay("mixed") == replay("reverse") and replay("two") == replay(
        "with_base"
    ) != replay("twice")


def quant(get):
    raw = get("pack4")
    t = raw["sample"]
    for i, s in enumerate(t["scales"]):
        offset = (i % 2) * 16 + i // 2 * 4
        q, z = [(t[k] >> offset) & 15 for k in ("word", "zero")]
        assert (q - z) * s == t["decoded"][i]
        print(
            "37　通道",
            i,
            "位移",
            offset,
            "量化码",
            q,
            "零点",
            z,
            "重建",
            round((q - z) * s, 7),
        )
    assert raw["before"] == raw["groups"] * 128 * 2
    # Each group uses 128 codes, one FP16 scale, and one four-bit zero point.
    packed_bytes = raw["groups"] * (128 * 4 + 16 + 4) // 8
    for tag in ["half", "marlin", "awq"]:
        d = get(tag)
        assert d["math"]["rel"] < 0.002 and d["half"]["x"]["rel"] == 0
        if tag != "half":
            assert (
                d["choice"] == "auto_awq" and d["half"]["y"]["rel"] > d["math"]["rel"]
            )
            assert get("half")["params"] - d["params"] == raw["before"] - packed_bytes
            assert d["before"]["qweight"][0] == [1024, 512]
        assert d["processed"][1] >= max(
            d[key][0] for key in ("empty", "filled", "processed")
        )
        assert d["ready"][0] >= d["params"]
        times = d["timing"]
        for t0 in times.values():
            assert t0["median_us"] == median(t0["us"]) and t0["error"]["rel"] < 0.002

        def kernel(n, part):
            return any(part in text for text in times[str(n)]["kernels"])

        if tag == "marlin":
            assert (
                d["after"]["qweight"][0] == [64, 8192]
                and d["kernel"] == "MarlinLinearKernel"
            )
            assert all(kernel(n, "marlin::Marlin") for n in times)
            assert (
                d["bad"]["method"] == "AutoAWQLinearMethod"
                and "not aligned" in d["bad"]["error"]
            )
        if tag == "awq":
            assert d["before"] == d["after"] and d["overrides"] == 112
            assert kernel(255, "gemm_forward_4bit") and kernel(
                256, "dequantize_weights"
            )
        print(
            tag,
            "MiB",
            round(d["params"] / 2**20, 2),
            "首选",
            d["first"],
            "各形状中位 μs",
            [round(t0["median_us"], 2) for t0 in times.values()],
            "含提示的每秒输出",
            round(16000 / median(d["requests_ms"]), 2),
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not disable replay assertions with -O")
    chapters = dict(
        zip(["33", "34", "35", "36", "37"], [loading, pooling, media, adapters, quant])
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", choices=[*chapters, "all"])
    parser.add_argument("--root", default=ROOT, type=Path)
    args = parser.parse_args()

    def load(name):
        return json.loads((args.root / (name + ".json")).read_text(encoding="utf8"))

    for key, fn in chapters.items():
        if args.chapter in ("all", key):
            fn(load)
