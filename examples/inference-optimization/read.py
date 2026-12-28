"""Reconstruct placements, state checks and GPU launches. Standard library only."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path


def load(folder, name):
    return json.loads((folder / (name+".json")).read_text(encoding="utf-8"))


def rows(t):
    """Decode the four device arrays independently of the allocator."""
    q, k, pages, last = t["layout"]
    assert len(q) == len(k) == len(last)+1 == len(t["names"])+1
    assert q[0] == k[0] == 0 and k[-1] == len(pages)
    for j, name in enumerate(t["names"]):
        table = pages[k[j]:k[j+1]]
        assert table == t["pages"][j] and 1 <= last[j] <= 16
        end = (len(table)-1)*16 + last[j]
        count = q[j+1]-q[j]
        assert 0 < count <= end == len(t["inputs"][name])
        for i in range(count):
            pos = end - count + i
            p, slot = divmod(pos, 16)
            yield name, pos, t["inputs"][name][pos], table[p], slot


def check_history(s):
    """Only this recording: private pages, no migration, B exits after turn 1."""
    old = {"A": (15, [2]), "B": (14, [0])}
    for step, t in enumerate(s["turns"], 1):
        q, k, pages, last = t["layout"]
        if any(p not in range(3) for p in pages):
            raise ValueError("页号越界")
        following = {}
        for j, name in enumerate(t["names"]):
            table = pages[k[j]:k[j+1]]
            length, previous = old.get(name, (0, []))
            end = (len(table)-1)*16 + last[j]
            if end - length != q[j+1]-q[j]:
                raise ValueError("本轮新增行数与旧长度不符")
            for pos in range(length):
                page = pos // 16
                if table[page] != previous[page]:
                    raise ValueError(f"第 {step} 轮 {name}[{pos}] 原来在页 {previous[page]}，"
                                     f"现在读页 {table[page]}")
            following[name] = end, table
        if len(set(pages)) != len(pages):
            raise ValueError("独占页被重复使用")
        old = following


def counterexample(s):
    check_history(s)
    wrong = deepcopy(s)
    second = wrong["turns"][1]
    assert second["names"] == "CA" and second["pages"] == [[0], [2, 1]]
    second["pages"][1][0] = 0
    second["layout"][2][1] = 0
    assert list(rows(second)) == list(rows(s["turns"][1]))
    print("第二轮四行新增写址不变", second["writes"])
    try:
        check_history(wrong)
    except ValueError as error:
        print("旧历史检查拒绝此页表", error)
    else:
        raise AssertionError("未检出错误页表")


def turns(s):
    check_history(s)
    # Both requests here consume all known input and sample once per turn.
    first, second = s["turns"]
    assert first["names"] == "AB" and second["names"] == "CA"
    assert second["inputs"]["A"] == first["inputs"]["A"]+[first["delivered"][0]]
    for step, t in enumerate(s["turns"], 1):
        flat = list(rows(t))
        assert [r[1] for r in flat] == t["pos"] and [r[2] for r in flat] == t["ids"]
        assert [list(r[3:]) for r in flat] == t["writes"]
        assert len(set(tuple(r[3:]) for r in flat)) == len(flat)
        assert [end-1 for end in t["layout"][0][1:]] == t["take"]
        pairs = sum(r[1]+1 for r in flat)
        print(f"第 {step} 轮 {t['names']}　每头 {pairs} 对，投影行 {t['take']}")
        for row, (name, pos, token, page, slot) in enumerate(flat):
            print(f"  {row}  {name}[{pos}]  token {token:<6} → 页 {page} 槽 {slot}")
        for j, n in enumerate(t["names"]):
            u, p = t["draws"][j], t["p"][j]
            assert 0 <= u < 1 and abs(sum(p)-1) < 1e-6
            rank = int(u >= p[0]) + int(u >= p[0]+p[1])
            token = t["top3"][j][rank]
            assert token == t["delivered"][j]
            print(f"  {n}  u={u:.6f} → 候选 {rank+1} → {token} {t['text'][j]!r}")


def state(m, split, prefix):
    v = m["storage"]
    offset = sum(i*d for i, d in zip((0, 2, 0, 15, 0, 0), v["pool"]["stride"], strict=True))
    delta = offset*v["pool"]["element"]
    assert offset == v["k"]["offset"] and delta == v["k_byte_delta"]
    print("K offset", offset, "elements,", delta, "bytes")
    for t in m["schedule"]["turns"]:
        print("输入快照", t["ids"], "第二轮读原视图", t["ids_view_after_second"])
    for name in ["unused", "take", "live", "reverse", "remap"]:
        c = m["controls"]
        print(name, "TV", {i: round(v["tv"], 6) for i, v in c[name].items()},
              "不同位置", c[name+"_changed_slots"], "输出", c[name+"_out"])
    print("整段 HF 参照：TV、最大相对向量差")
    for r in m["verification"]:
        print(r["turn"], r["name"], f'{r["tv"]:.7f}', round(max(r["slots"]), 6))
    print("逐请求、原切分、连续物理页")
    for k, v in m["isolated"].items():
        print(k, "TV", round(v["output"]["tv"], 7), "不同位置", v["changed_positions"])
    print("B 所有路径，概率与 u=0.55 时的编号")
    assert split["ids"] == m["schedule"]["turns"][0]["inputs"]["B"]
    for key, r in split["distributions"].items():
        print(key, [round(p, 6) for p in r["p"]], r["hypothetical"])
    for name, distances in split["pairs"].items():
        print(name, "第 14–16 位 TV", [round(x["tv"], 6) for x in distances])

    print("A 固定 17 行只改末两项，前缀不同分量", prefix["changed_fixed_length"])
    print("不同长度下的首层投影", prefix["projection"])
    for name, v in prefix["tests"].items():
        print(name, "首两层不同分量", v["changed_per_layer"][:2],
              "第 14 层目标向量相对差", round(v["v5h6_relative"][14], 6))


def timeline(trace, focus):
    host = {x[0]: x[1:] for x in trace["host"]}
    assert len(host) == len(trace["host"])
    if focus is not None:
        if focus not in host:
            raise SystemExit("该采集没有这个 API 关联号")
        print(focus, host[focus], trace["events"].get(str(focus), ""))
        for row in trace["gpu"]:
            if row[0] == focus:
                print(row)
        return
    for step in [1, 2]:
        prefix = f"turn{step}/"
        api = {k: v for k, v in host.items() if v[1].startswith(prefix)}
        gpu = [op for op in trace["gpu"] if op[0] in api]
        kernels = [op for op in gpu if op[1] == "KERNEL"]
        sync = [v for v in api.values() if v[1] == prefix+"prepare"
                and v[0].startswith("cudaStreamSynchronize")]
        print("准备阶段主机流同步", len(sync), "次，共", sum(v[3]-v[2] for v in sync), "ns")
        for kind, direction in [(1, "H2D"), (2, "D2H")]:
            transfers = [(op[0], op[5]) for op in gpu if op[1] == "MEMCPY"
                         and op[-1] == kind and api[op[0]][1] == prefix+"prepare"]
            print("准备阶段", direction, "（关联号，字节）", transfers)
        print(step, len(kernels), "kernels", Counter(api[x[0]][1].split('/')[1] for x in kernels))
        forward = [op for op in kernels if api[op[0]][1].startswith(prefix+"forward")]
        print("主干与词表占用的内核区间之和(ns)", sum(r[4]-r[3] for r in forward),
              "首尾跨度(ns)", max(r[4] for r in forward)-min(r[3] for r in forward))
        for k, kind, stream, start, end, *what in gpu:
            name, scope, left, right = api[k]
            if scope.count("/") > 1 or scope.endswith("/return"):
                print(f"  {k} {scope}  host {right-left} ns → stream {stream}  {what[0]}  {end-start} ns")
        for k, row in api.items():
            if str(k) in trace["events"]:
                print(" ", k, row[0], trace["events"][str(k)])


def inspect_trace(data):
    print("独立细查采集，关联号只在本次采集内使用")
    for step in [1, 2]:
        for scope in data["selection"]:
            ids = {k: api for k, api, label, *_ in data["host"]
                   if label.startswith(f"turn{step}/") and label.endswith("/"+scope)}
            gpu = [(op[0], op[5]) for op in data["gpu"] if op[0] in ids]
            sync = [k for k, api in ids.items() if api.startswith("cudaStreamSynchronize")]
            print(step, scope, "设备活动", gpu, "主机流同步", sync)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=["turns", "counterexample", "state", "trace"], nargs="?", default="turns")
    cli.add_argument("--id", type=int, help="one correlation ID in trace")
    cli.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent/"results")
    args = cli.parse_args()
    if args.part == "trace":
        timeline(load(args.dir, "activity"), args.id)
        if args.id is None and (args.dir / "focus.json").is_file():
            inspect_trace(load(args.dir, "focus"))
    elif args.part == "counterexample":
        counterexample(load(args.dir, "model")["schedule"])
    elif args.part == "state":
        state(load(args.dir, "model"), load(args.dir, "split"), load(args.dir, "prefix"))
    else:
        turns(load(args.dir, "model")["schedule"])
