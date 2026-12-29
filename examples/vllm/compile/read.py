"""Read the supplied v0.36.0 observations on any computer using Python 3.10+."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from studies import CASES, check_history, compare, successor

DEFAULT = Path(__file__).resolve().parents[1] / "results/compile"
ROOT = DEFAULT


def get(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def text(name):
    return (ROOT / (name + ".txt")).read_text()


def steps(name):
    return {row["name"]: row for row in get(name)["steps"]}


def capture():
    for batch in steps("cold").values():
        n, t = batch["valid"], batch["desc"][1]
        offsets = batch["starts"]
        assert n == offsets[-1] <= t
        assert batch["take"] == [pos - 1 for pos in offsets[1:]]
        assert batch["shape"] == [len(batch["take"]), 151936]
        print(batch["name"], "有效 / 主干", n, t, "取行", batch["take"], "词表", batch["shape"])
    b = get("boundaries")
    print("行数、加法、累计图数", b["guards"], "显式中断", b["interruption"])
    print("FX 依赖")
    print("\n".join(s for s in text("backbone").splitlines()
                    if "kv_cache_dummy_dep" in s or "%attn_output :" in s))


def split():
    for name in ("cold", "cut", "overload"):
        r = get(name)
        p = r["parts"]
        n = sum(not boundary for _, boundary, _ in p)
        deps = [ops for _, _, ops in p if any("cache_update" in f for f in ops)]
        assert len(deps) == 28
        assert all(ops == ["vllm.unified_kv_cache_update",
                           "vllm.unified_attention_with_output"] for ops in deps)
        assert len(p) == r["counters"]["num_piecewise_graphs_seen"]
        assert n == steps(name)["pair0"]["replays"] == r["counters"]["num_backend_compilations"]
        assert 9*n+3 == r["counters"]["num_cudagraph_captured"]
        print(name, "段数、普通段、捕获", len(p), n, 9*n+3, "第二段", p[1][2])
    print("名称与切分判定", get("overload")["decisions"])


def fusion():
    p = get("upstream")["pattern"]
    print("独立小图  εQ、εK、匹配次数、Q/K/V 最大差")
    for tag, row in p.items():
        print(tag, *row)
    for tag in ("on", "heads"):
        print(tag, "匹配", get(tag)["passes"])
        for label, d in get("timeline")["trace-"+tag].items():
            assert median(d["times_ns"])/1e6 == d["median_ms"]
            print(label, "活动、重放、融合、整步中位数 ms", d["operations"],
                  d["graph_calls"], d["fused"], round(d["median_ms"], 3))
        events = text("trace-"+tag).splitlines()
        first = get("timeline")["trace-"+tag]["pair-prompt"]
        assert len(events) == first["operations"]
        assert sum("fusedQKNormRopeKernel" in s for s in events) == first["fused"]
    x = get("numerics")
    print("读取 A 的前缀，后继输入固定为 6602")
    for now in ("on", "heads"):
        for history in ("on", "heads"):
            name = now if now == history else "cross-"+now
            assert x[name]["page_hash"][1] == x[history]["page_hash"][0]
            row = steps(name)["next0"]
            assert row["ids"] == [6602] and row["pos"] == [16]
            print("前向", now, "历史", history, "相对原始实现", x[name]["next0"][0])


def reuse():
    build = get("reuse")
    entries = build["calls"]
    assert [v["index"] for v in entries] == list(range(29))
    assert [v["index"] for v in entries if v["early"]] == list(range(2, 28))
    assert [v["object"] for v in entries] == [0] + [1]*27 + [2]
    print("头数改写组 · 独立冷构建")
    print("进入、提前返回、不同对象、Pass 匹配", len(entries),
          sum(v["early"] for v in entries), len({v["object"] for v in entries}), build["passes"])
    for label, x in get("index").items():
        group = Counter(x["pieces"].values())
        assert len(group) == get(label)["counters"]["num_compiled_artifacts_saved"]
        print(label, "后端、AOT、分段文件、各产物引用数", x["backend"],
              x["aot"][:10], x["source"][:10], list(group.values()))
        if label == "cold":
            assert sorted(group.values()) == [1, 1, 27]
            sizes = x["payload"]
            print("重复存放、去重、完整文件", sum(n*sizes[d] for d, n in group.items()),
                  sum(sizes.values()), x["model_bytes"])
    for label in ("cold", "warm"):
        m = get(label)["counters"]
        print(label, "编译、装载子产物、装载 AOT、设备捕获",
              *(m[k] for k in ("num_inductor_compiles", "num_compiled_artifacts_loaded",
                               "num_aot_artifacts_loaded", "num_cudagraph_captured")))
    print("临时模块", get("boundaries")["invalidation"])


def dispatch():
    for k, row in steps("cold").items():
        print(k, "提示、解码资格、统一长度、描述", row["prefill"], row["eligible"],
              row["uniform"], row["desc"])
    for n, limit, micro, flags, result in get("boundaries")["dispatch"]:
        print("候选", n, limit, micro, flags, result)
    for tag in ("cold", "exact", "wide", "small", "strict64", "strict128"):
        step = steps(tag)["pair0"]
        assert all(step[k] == steps("cold")["pair0"][k] for k in ("ids", "pos", "starts", "take"))
        sizes = get(tag)["requested"]["prefill_cudagraph_capture_token_sizes"]
        viable = [s for s in sizes if s >= step["valid"]]
        assert step["desc"][:2] == (["PIECEWISE", min(viable)] if viable else ["NONE", step["valid"]])
        num = get("numerics")[tag]
        print(tag, step["desc"][:2], "重放", step["replays"], "B 两列", num["B"],
              "相对 cold", num["pair0"][1])
    print("首层 33 行", list(get("layers")["differences"].items())[:4])
    print("替换实验", get("layers")["scores"])
    print("联合投影", get("projection"))
    print("后段裁剪  模式、实际行、准备行、阈值、裁剪批次行数")
    for name, rows in get("upstream")["suffix"].items():
        print(name)
        for mode, n, size, limit, select in rows:
            if n == 401:
                use = mode == "NONE" or mode == "PIECEWISE" and limit is not None and size >= limit
                assert select == (1+128+100 if use else None)
            else:
                assert n == 601 and select in (1+300+128, 1+128+128)
            print(mode, n, size, limit, select)


def lifetime():
    for name, batch in steps("cold").items():
        assert batch["buffers"] == steps("cold")["pair0"]["buffers"]
        slots = []
        for i, table in enumerate(batch["pages"]):
            start, end = batch["starts"][i:i+2]
            slots.extend(16*table[p//16] + p%16 for p in batch["pos"][start:end])
        assert batch["writes"] == slots + [-1]*(batch["desc"][1]-len(slots))
        print(name, "页表", batch["pages"], "最后写槽", slots[-1], "重放", batch["replays"])
    print("返回视图", get("output"))
    print("启动错误", text("failure").strip())
    assert "compile_all_ranges" in get("bad")["errors"][1]
    for case in ("cold", "copy", "foreign"):
        check_history(case, steps(case))
        s = steps(case)["next0"]
        assert s["pages"] == [[1, 3]] and s["answers"]["append"][0] == 16
        num = get("numerics")[case]
        winners, values = successor(case, s, num)
        if ROOT.resolve() == DEFAULT.resolve():
            wrong = case == "foreign"
            assert s["answers"]["append"][1] == [11]
            assert winners == ([11, 220] if wrong else [11])
            assert [values[k] for k in ("11", "220")] == (
                [24.125, 24.125] if wrong else [29.75, 18.5])
            assert num["next_top2"][1] == ([220, 24.125] if wrong else [323, 26.375])
            assert num["within"]["changed"] == (151427 if wrong else 0)


if __name__ == "__main__":
    sections = dict(zip(map(str, range(20, 26)),
                        (capture, split, fusion, reuse, dispatch, lifetime)))
    p = argparse.ArgumentParser(description=__doc__)
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    p.add_argument("chapter", nargs="?", choices=[*sections, "all"])
    p.add_argument("--case", choices=CASES)
    p.add_argument("--root", type=Path, help="run directory for --case or packaged results for chapters")
    args = p.parse_args()
    if bool(args.chapter) == bool(args.case):
        p.error("choose one chapter, all, or --case NAME")
    if args.case:
        tags = CASES[args.case]
        if args.root is None:
            compare(args.case, {t: get(t) for t in tags}, get("numerics"))
        else:
            path = args.root / "summary" / (args.case + ".json")
            if not path.is_file():
                p.error(f"run compile/report.py --case {args.case} --root {args.root} first")
            data = json.loads(path.read_text())
            assert data["case"] == args.case and data["baseline"] == tags[0]
            compare(args.case, data["runs"], data["numerics"])
        raise SystemExit
    ROOT = args.root or DEFAULT
    for number, run in sections.items():
        if args.chapter in (number, "all"):
            print("\n第", number, "章")
            run()
