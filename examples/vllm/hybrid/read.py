"""Offline, standard-library reader for Chapters 26 and 27."""

import argparse
import json
from pathlib import Path

from grid import points, count


def layout(cfg, plans, budget):
    page = 2 * 2 * 256 * 2
    conv = 3 * (3 * 16 * 128) * 2
    temporal = 16 * 128 * 128 * 4
    block = 64 * ((conv + temporal + 64 * page - 1) // (64 * page))
    size = block * page
    print("每位置 KV", page, "卷积", conv, "矩阵", temporal, "块长", block, "每层页", size)
    groups = cfg["groups"]
    width = max(len(g["layers"]) for g in groups)
    n = cfg["num_blocks"]
    assert all(
        g["page_bytes"] == size == g["block_stride"]
        and g["layer_stride"] == size * n
        and g["total_bytes"] == size * n * width
        and g["offset"] == 0
        for g in groups
    )
    assert cfg["free"] == n - 1 and cfg["lookup"] == [[3], [0, 1, 2]]
    for j, g in enumerate(groups):
        print("组", j, g["layers"], "每请求规划", g["max_blocks"])
    print("查找分组", cfg["lookup"])
    required = sum(g["max_blocks"] for g in groups)
    assert int(n / required * 2048) == cfg["kv_cache_size_tokens"]
    b, r = divmod(budget * 2**20, size * width)
    print("按固定布局推算", budget, "MiB", b, "个块，余", r, "字节")
    print("沿用 2048 长度与既定配置估算", int(b / required * 2048), "个位置，不含准入判断")
    for p in plans:
        print("规划器", p["counts"], "组宽", p["slots"], "空槽", p["padding"], p["groups"])


def algorithm(log, partial):
    e = log["example"]
    sets = points(e["masks"], 5)
    assert [sorted(s) for s in sets] == e["sets"]
    cap = 20
    for group, upper, result in e["calls"]:
        assert upper == cap and result == 4 * max(i for i in sets[group] if 4 * i <= upper)
        print(["全注意力", "滑窗", "递推"][group], upper, "→", result)
        cap = result
    assert cap == e["hit"] == 4 * max(set.intersection(*sets))
    assert count() == log["sweep"]
    print("可跳过", cap, "项，各组返回的块表", e["groups"])
    print(
        "穷举", log["sweep"]["cases"], "组，独立取最小值出错", log["sweep"]["min_wrong"], "次。"
    )
    for row in partial["trials"]:
        assert row["now"] == all(row["ready"])
        print(
            "命中",
            row["hit"],
            "页号",
            row["selected"],
            "可读",
            row["ready"],
            "本轮复制" if row["now"] else "下一轮复制",
            row["copies"],
        )
    print("保持同一请求，限制查询上限。最后一次才登记长度 6 的全注意力页。")
    for row in partial["bounds"]:
        print("上限", row["limit"], "命中", row["hit"], "页号", row["selected"])


def copy_cost(step):
    # record.py checks every run in a view tiles one contiguous range
    # beginning at the slot's page start. Take the union within each slot.
    assert step["copy_ids"] == step["copies"]
    pairs = len(step["copies"])
    assert len({dst for _, dst in step["copies"]}) == pairs
    sizes = {}
    total = 0
    for view in step["copy_views"]:
        assert view["start"] == 0
        slot = view["slot"]
        n = view["runs_per_pair"] * view["bytes_per_run"]
        sizes[slot] = max(n, sizes.get(slot, 0))
        total += n
    print(
        "    目标地址并集",
        sum(sizes.values()) * pairs / 2**20,
        "MiB，复制区间合计",
        total * pairs / 2**20,
        "MiB",
    )


def branch(on, off):
    for name, requests in [("开", on), ("关", off)]:
        print("共享分支检查点", name, "。span 为左闭右开区间，hit 为可跳过的词元数。")
        assert requests["seed"]["evicted"] in [
            r[2] for r in requests["seed"]["index"] if r[:2] == [1, 768]
        ]
        assert requests["B"]["lookup"]["junction"] == 768
        for uid in ["A", "hit", "seed", "B", "C", "long", "branch", "repeat"]:
            row = requests[uid]
            start = row["lookup"]["hit"]
            print(uid, row["lookup"])
            for x in row["steps"]:
                lo, hi = x["span"]
                assert lo == start and hi > lo
                start = hi
                print(
                    "  ",
                    "span",
                    x["span"],
                    "块表",
                    x["tables"],
                    "复制",
                    x["copies"],
                    "导出",
                    x["export"],
                )
                if x["copies"]:
                    copy_cost(x)
                    assert all(x["equal_before_forward"])
                    print("    执行后与原值相同 [源, 目标]", x["unchanged"])
            assert row["steps"][-1]["successor_input"] == [6602]
            assert start == row["length"] + 1 and row["free_after"] == 34
        assert requests["C"]["lookup"]["hit"] == (768 if name == "开" else 576)


def provenance(run, scores):
    print("18 层导出 [页号，偏移，矩阵类型]", run["exports"])
    assert len(run["exports"]) == 18 and len(run["matches"]) == 24
    for i in range(24):
        matches = run["matches"][str(i)]
        assert matches[1 if i % 4 == 1 else 0]
        print(
            i,
            "沿用 A 与 B",
            matches,
            "两份状态的差异数、最大绝对差、相对二范数",
            run["AB"][str(i)],
        )
    print("只有 A 相符", [i for i, v in run["matches"].items() if v == [True, False]])
    print("只有 B 相符", [i for i, v in run["matches"].items() if v == [False, True]])
    print("括号内为约束前最高分集合、相对 hit 不同的分数个数、总变差距离。")
    for k, rows in scores.items():
        print(
            k,
            [
                (
                    s["joint_max"],
                    s["versus_hit"]["different"],
                    round(s["versus_hit"]["tv"], 6),
                )
                for s in rows
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "section",
        nargs="?",
        default="all",
        choices=["26", "27", "lookup", "branch", "scores", "all"],
    )
    parser.add_argument("--mib", type=int, default=240)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1] / "results/hybrid"
    )
    args = parser.parse_args()
    if args.mib < 1:
        parser.error("use a positive MiB budget")

    def load(k):
        return json.loads((args.root / (k + ".json")).read_text())

    if args.section in ("26", "all"):
        layout(load("on/events")["layout"], load("plans"), args.mib)
    if args.section in ("27", "lookup", "all"):
        algorithm(load("lookup"), load("partial"))
    if args.section in ("27", "branch", "all"):
        branch(load("on/events")["requests"], load("off/events")["requests"])
    if args.section in ("27", "scores", "all"):
        provenance(load("lineage/events"), load("scores"))
