"""Offline, standard-library reader for Chapters 26 and 27."""

import argparse
import json
import math
from pathlib import Path

from grid import points, count

DEFAULT = Path(__file__).resolve().parents[1] / "results/hybrid"
VOCAB = 248320


def layout(cfg, plans, budget):
    page = 2 * 2 * 256 * 2
    conv = 3 * (3 * 16 * 128) * 2
    temporal = 16 * 128 * 128 * 4
    block = 64 * ((conv + temporal + 64 * page - 1) // (64 * page))
    size = block * page
    print(
        "每位置 KV", page, "卷积", conv, "矩阵", temporal, "块长", block, "每层页", size
    )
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
    print(
        "沿用 2048 长度与既定配置估算", int(b / required * 2048), "个位置，不含准入判断"
    )
    for p in plans:
        print(
            "规划器", p["counts"], "组宽", p["slots"], "空槽", p["padding"], p["groups"]
        )


def algorithm(log, partial):
    e = log["example"]
    sets = points(e["masks"], 5)
    assert [sorted(s) for s in sets] == e["sets"]
    cap = 20
    for group, upper, result in e["calls"]:
        assert upper == cap and result == 4 * max(
            i for i in sets[group] if 4 * i <= upper
        )
        print(["全注意力", "滑窗", "递推"][group], upper, "→", result)
        cap = result
    assert cap == e["hit"] == 4 * max(set.intersection(*sets))
    assert count() == log["sweep"]
    print("可跳过", cap, "项，各组返回的块表", e["groups"])
    print(
        "穷举",
        log["sweep"]["cases"],
        "组，独立取最小值出错",
        log["sweep"]["min_wrong"],
        "次。",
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


def check_restore(on, lineage, reference):
    layers = on["layout"]["groups"][1]["layers"]
    assert layers == [1, 5, 9, 13, 17, 21]
    target = set(map(str, layers))
    requests = on["requests"]
    for name in ("hit", "C", "restored"):
        req = requests[name]
        first, last = req["steps"]
        assert req["lookup"]["hit"] == 768 and first["span"] == [768, 771]
        assert last["span"] == [771, 772] and last["successor_input"] == [6602]
        assert first["intervention"] == ("restore" if name == "restored" else None)
        old = req["lookup"]["blocks"]
        new = first["tables"]
        # Both spans end before 1152. The full KV page and all four
        # private continuations remain in place in this single-request run.
        assert len(old) == len(new) == 4 and all(len(row) == 2 for row in old + new)
        assert [v[0] for v in new] == [v[0] for v in old] == [0, 0, 0, old[3][0]]
        assert last["tables"] == new and last["copies"] == []
        if name == "restored":
            assert first["device_tables"] == last["device_tables"] == new
        src = [v[1] for v in old]
        dst = [v[1] for v in new]
        live = src + dst + [old[3][0]]
        assert len(set(live)) == 9
        assert all(0 < b < on["layout"]["num_blocks"] for b in live)
        assert first["copies"] == first["copy_ids"]
        assert sorted(map(tuple, first["copies"])) == sorted(zip(src, dst, strict=True))
        assert first["equal_before_forward"] == [True] * 4
        assert [pair[0] for pair in first["unchanged"]] == [True] * 4
    # These are measurements after copying into the private blocks but before
    # the model modifies them. Use the restored run's own physical IDs.
    first = requests["restored"]["steps"][0]
    private = first["tables"][1][1]
    blocks = {k for pair in first["copies"] for k in pair}
    audit = first["restore_audit"]
    assert set(audit["layers"]) == target
    for layer in target:
        assert audit["layers"][layer] == dict(dst=private, equals_hit=[True, True])
    assert audit["unchanged"] == {str(b): True for b in blocks if b != private}
    changed = first["different_from_hit"]
    print("恢复前有差异的层", list(changed), "实际写入组 1 私有页", private)
    if reference:
        assert set(changed) == target
        assert all(len(pair) == 2 and min(pair) > 0 for pair in changed.values())
        assert changed == requests["C"]["steps"][0]["different_from_hit"]
        assert changed == {k: [v[0] for v in lineage["AB"][k]] for k in target}


def check_scores(scores, on, off, lineage, reference):
    requests = {
        k: on["requests"][k]
        for k in ("cold", "hit", "C", "restored", "repeat", "conv", "state")
    }
    requests.update(off=off["requests"]["C"], lineage=lineage["requests"]["C"])
    assert set(scores) == set(requests)
    for tag, req in requests.items():
        samples = [s for s in req["steps"] if s["answers"]]
        assert len(samples) == len(scores[tag]) == 2
        assert [s["answers"][0][1] for s in samples] == [[6602], [6602, 6602]]
        for i, x in enumerate(scores[tag]):
            winners, values = x["joint_max"], x["selected"]
            assert winners and all(type(k) is int for k in winners)
            assert winners == sorted(set(winners))
            assert 0 <= winners[0] <= winners[-1] < VOCAB
            assert winners[0] == x["first"] == samples[i]["top"]
            assert set(values) == {"13", "220", "317", "383", "806"}
            assert all(math.isfinite(v) for v in values.values())
            known = set(map(int, values)).intersection(winners)
            if known:
                assert known == {
                    int(k) for k, v in values.items() if v == max(values.values())
                }
            for base in ("hit", "cold"):
                y = scores[base][i]
                d = x["versus_" + base]
                n, m, tv = d["different"], d["max_abs"], d["tv"]
                assert type(n) is int and 0 <= n <= VOCAB
                assert math.isfinite(m) and m >= 0 and 0 <= tv <= 1
                assert (n == 0) == (m == 0)
                delta = [abs(v - y["selected"][k]) for k, v in values.items()]
                assert sum(v > 0 for v in delta) <= n and max(delta) <= m
                # An additive constant can change all scores without changing softmax.
                # A max logit change m bounds the odds of any event by a
                # factor exp(2m). Its probability can move by at most tanh(m/2).
                assert tv <= math.tanh(m / 2) + 1e-12
                if n == 0:
                    assert tv == 0 and winners == y["joint_max"]
                    assert x == y
                if tag == base:
                    assert n == 0
            # Hamming, L-infinity and TV are distances on the same three
            # rows (or distributions). No side can exceed the sum of the others.
            for field in ("different", "max_abs", "tv"):
                a = x["versus_hit"][field]
                b = x["versus_cold"][field]
                c = scores["hit"][i]["versus_cold"][field]
                assert abs(a - b) <= c + 1e-12 and c <= a + b + 1e-12
    for i in range(2):
        assert scores["hit"][i]["versus_cold"] == scores["cold"][i]["versus_hit"]
    if reference:
        assert scores["C"] == scores["lineage"]
        assert scores["restored"] == scores["hit"]
        assert [s["versus_hit"]["different"] for s in scores["C"]] == [198826, 198859]
    print("恢复后两行相对 hit", [s["versus_hit"] for s in scores["restored"]])


def provenance(run, scores, on, off, reference):
    check_restore(on, run, reference)
    check_scores(scores, on, off, run, reference)
    print("18 层导出 [页号，偏移，矩阵类型]", run["exports"])
    assert len(run["exports"]) == 18 and len(run["matches"]) == 24
    for i in range(24):
        matches = run["matches"][str(i)]
        if reference:
            assert matches == ([False, True] if i % 4 == 1 else [True, False])
        else:
            assert len(matches) == 2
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
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "section",
        nargs="?",
        default="all",
        choices=["26", "27", "lookup", "branch", "scores", "all"],
    )
    parser.add_argument("--mib", type=int, default=240)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument(
        "--check-reference",
        action="store_true",
        help="also require the published layer and restoration results",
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
        reference = args.check_reference or args.root.resolve() == DEFAULT.resolve()
        print("核对随书结论" if reference else "核对本地记录的一致性，保留数值差异")
        provenance(
            load("lineage/events"),
            load("scores"),
            load("on/events"),
            load("off/events"),
            reference,
        )
