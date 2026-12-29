"""Python 3.10+, standard library. Inspect records, never import vLLM on this path."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCK = 28 * 2 * 8 * 128 * 2 * 16  # 16 positions, Qwen3-1.7B, BF16 KV


def events(root, mode, role="front"):
    path = root / mode / (role + ".txt")
    if not path.exists():
        raise SystemExit(f"缺少记录 {path}")
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    if not rows or [r["i"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"事件序号不连续 {path}")
    if role == "front" and rows[-1]["event"] != "done":
        raise ValueError(f"采集尚未成功结束 {path}")
    return rows


def select(rows, name):
    return [r for r in rows if r["event"] == name]


def one(rows, name):
    (result,) = select(rows, name)
    return result


def generation(root):
    rows = events(root, "single")
    send = select(rows, "send")[0]
    uid = send["uid"]
    known = send["ids"].copy()
    out = []
    print(f"提示 {len(known)} 项  {uid}")
    # A enters an empty engine. No prompt chunking or speculation in this case.
    positions, deliveries = [], []
    for r in rows:
        if r["event"] == "batch" and uid in r["uids"]:
            positions.append(r["pos"])
            assert r["uids"] == [uid]
            assert [known[p] for p in r["pos"]] == r["ids"]
            assert r["pos"][r["take"][0]] == len(known) - 1
            print("输入", r["ids"], "位置", r["pos"], "取行", r["take"])
        if r["event"] == "packet":
            for who, delta, reason in r["items"]:
                if who == uid:
                    known.extend(delta)
                    out.extend(delta)
                    print("核心新增", delta, reason)
        if r["event"] == "delivered":
            for msg in r["outputs"]:
                if msg["key"] == send["key"]:
                    choice = msg["choices"][0]
                    deliveries.append((len(out), msg["finished"]))
                    assert choice["ids"] == out
                    print(
                        "前端累计", out, repr(choice["text"]), "结束", msg["finished"]
                    )
    n = len(send["ids"])
    assert len(out) == send["limit"] == 2
    assert positions == [list(range(n)), [n]], positions
    assert deliveries == [(1, False), (2, True)], deliveries


def physical(n, strides, g):
    return sum((n * s + g - 1) // g * g for s in strides)


def memory(root, delta):
    rows = events(root, "single")
    w = one(rows, "weights")
    print("首层 QKV", w["shape"], "输入输出共享首地址", w["tie_storage"])
    for part in w["segments"]:
        print(
            part["name"], part["shape"], "起始行", part["offset"], "相等", part["equal"]
        )
    assert all(part["equal"] for part in w["segments"])
    for mode in ("single", "budget"):
        rows = events(root, mode)
        initial = one(rows, "determine_available_memory")
        ready = one(rows, "ready")
        print(
            mode,
            "初估或指定",
            initial["kv"],
            "按内容取整",
            initial["kv"] // BLOCK,
            "启动块数",
            ready["blocks"],
            "可分配",
            ready["free"],
        )
        assert ready["blocks"] == ready["free"] + 1
        if mode == "single":
            assert ready["blocks"] == initial["kv"] // BLOCK
            continue
        if not select(rows, "measured"):
            print("本次没有预热后重测记录，检查是否走固定缓存路径。")
            continue
        m = select(rows, "measured")[0]
        rec = select(rows, "fit")[-1]
        used = m["init_free_memory"] - m["free_memory"] - m["committed_bytes"]
        ceiling = (
            m["free_memory"]
            + m["committed_bytes"]
            - max(m["floor"], int(m["fraction"] * m["transient_peak_bytes"]))
        )
        transient = max(m["transient_peak_bytes"], m["torch_reserve_growth_bytes"])
        allowed = max(0, min(ceiling, m["requested_memory"] - used) - transient)
        assert allowed == m["allowed"] == rec["budget"]
        print(
            "非 KV",
            used,
            "设备侧上界",
            ceiling,
            "临时峰值预留",
            transient,
            "剩余",
            allowed,
        )
        for mb in ([0, delta] if delta else [0]):
            budget = max(0, allowed + mb * (1 << 20))
            price = lambda n: physical(n, rec["strides"], rec["granule"])
            n = min(budget // BLOCK, rec["capacity"])
            while n and price(n) > budget:
                n -= 1
            print(
                "实测预算" if not mb else f"假设预算 {mb:+d} MiB",
                "整块",
                budget // BLOCK,
                "物理对齐后",
                n,
                "占用",
                price(n),
                "再加一块需要",
                price(n + 1),
            )
            if not mb:
                assert n == rec["count"] == ready["blocks"]


def context(root):
    baseline = None
    for mode in ("stream", "context"):
        front = events(root, mode)
        limit = one(front, "options")["args"]["max_model_len"]
        (request,) = [r for r in select(front, "begin") if r["case"] == "chat"]
        (packet,) = [
            r for r in select(front, "send") if r["key"].startswith("chatcmpl-")
        ]
        reply = one(front, "chat_reply")
        if baseline is None:
            baseline = request["body"], packet["ids"]
        assert baseline == (request["body"], packet["ids"])
        assert reply["usage"] == len(packet["ids"])
        requested = request["body"]["max_tokens"]
        assert packet["limit"] == min(requested, limit - reply["usage"])
        print(
            "上下文",
            limit,
            "提示",
            reply["usage"],
            "请求上限",
            requested,
            "实际生成上限",
            packet["limit"],
            "回复",
            repr(reply["text"]),
        )


def identity(root):
    rows = events(root, "single")
    children = [s for s in select(rows, "send") if s["key"] == "pair"]
    parent = next(x["internal"] for x in select(rows, "handle") if x["key"] == "pair")
    print("pair 的内部父编号", parent)
    seen = defaultdict(list)
    for p in select(rows, "packet"):
        for uid, ids, _ in p["items"]:
            seen[uid].extend(ids)
    outputs = [
        o for r in select(rows, "delivered") for o in r["outputs"] if o["key"] == "pair"
    ]
    assert len(outputs) == 1 and outputs[0]["finished"]
    choices = outputs[0]["choices"]
    assert len(children) == 2 and [c["index"] for c in choices] == [0, 1]
    for choice in choices:
        k = choice["index"]
        uid = children[k]["uid"]
        assert uid == f"{k}_{parent}" and seen[uid] == choice["ids"]
        print(uid, "种子", children[k]["seed"], "→", k, seen[uid])


def processes(root):
    identity(root)
    for mode in ("local-sync", "mp-sync", "local-auto", "mp-auto"):
        front, core = events(root, mode), events(root, mode, "core")
        names = {r["uid"]: r["key"] for r in select(front, "send")}
        assert set(names) == {r["uid"] for r in select(core, "accepted")}
        print(mode, one(front, "client")["client"], one(core, "ready")["scheduler"])

        def collect(records):
            result = defaultdict(list)
            for r in records:
                for uid, ids, _ in r["items"]:
                    result[uid].extend(ids)
            return dict(result)

        assert collect(select(front, "packet")) == collect(select(core, "confirmed"))
        for r in core:
            if r["event"] == "accepted":
                print(f"  {r['i']:2} 登记", names[r["uid"]])
            if r["event"] == "scheduled":
                work = " ".join(f"{names[k]}×{v}" for k, v in r["counts"].items())
                print(f"  {r['i']:2} 安排 #{r['seq']}", work or "无输入行")
            if r["event"] == "confirmed":
                print(
                    f"  {r['i']:2} 确认 #{r['seq']}",
                    [(names[x], y) for x, y, _ in r["items"]],
                )


def packed(root):
    rows = events(root, "rows", "core")
    owners = {r["uid"]: r["key"] for r in select(events(root, "rows"), "send")}
    for row in rows:
        if row["event"] == "scheduled":
            print("分配", {owners[k]: v for k, v in row["pages"].items()})
        if row["event"] == "batch":
            print("取行下标", row["take"], "各请求边界", row["starts"])
            for j, uid in enumerate(row["uids"]):
                sl = slice(*row["starts"][j : j + 2])
                print(
                    owners[uid],
                    "槽",
                    row["slots"][j],
                    "行范围",
                    sl.start,
                    sl.stop,
                    "输入",
                    row["ids"][sl],
                    "位置",
                    row["pos"][sl],
                )


def streams(root):
    front = events(root, "stream")
    core = events(root, "stream", "core")
    labels = {}
    for r in front:
        if r["event"] == "begin":
            case = r["case"]
        elif r["event"] == "send":
            labels[case] = r["uid"]
            print(case, r["uid"], r["kind"])
        elif r["event"] == "yield":
            y = r["choices"][0]
            print("  ", y["ids"], repr(y["text"]), y["reason"], y["stop"])
        elif r["event"] in (
            "sse",
            "http_done",
            "http_disconnect",
            "abort_return",
            "chat_reply",
        ):
            print(
                "  ",
                r["i"],
                r["event"],
                r.get("case", ""),
                repr(r.get("text", r.get("uids"))),
            )
    old, new = labels["cut"], labels["retry"]
    assert old != new and old in {
        u for r in select(front, "sending_abort") for u in r["uids"]
    }
    assert any(r["event"] == "http_done" and r["case"] == "retry" for r in front)
    # Follow the original internal ID, including confirmations of earlier work.
    confirmed = [item for r in select(core, "confirmed") for item in r["items"]]
    received = [item for r in select(front, "received") for item in r["items"]]
    assert [x for x in confirmed if x[0] == new] == [x for x in received if x[0] == new]
    decisions = set()
    cancelled = False
    for r in core:
        kind = r["event"]
        if kind == "scheduled" and {old, new}.intersection(r["counts"]):
            decisions.add(r["seq"])
        if kind == "confirmed" and cancelled:
            assert all(uid != old for uid, _, _ in r["items"])
        if kind == "cancel" and old in r["uids"]:
            cancelled = True
            print(
                r["i"],
                "撤销旧请求",
                r["before"]["free"],
                "→",
                r["free"],
                "槽",
                r["slots"],
            )
        if kind in ("confirmed", "scheduled") and r["seq"] in decisions:
            print(
                r["i"],
                kind,
                r["seq"],
                r.get("items", r.get("counts")),
                "槽",
                r["slots"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "chapter",
        nargs="?",
        default="1",
        choices=["1", "2", "3", "4", "rows", "context", "all"],
    )
    parser.add_argument("--root", type=Path, default=HERE / "results" / "entry")
    parser.add_argument(
        "--delta-mib", type=int, default=0, help="第 2 章，假设预热后多出若干 MiB"
    )
    opt = parser.parse_args()
    for name, func in [
        ("1", generation),
        ("2", memory),
        ("3", processes),
        ("4", streams),
        ("rows", packed),
        ("context", context),
    ]:
        if opt.chapter in (name, "all"):
            func(opt.root, opt.delta_mib) if name == "2" else func(opt.root)
