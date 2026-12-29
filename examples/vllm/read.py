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

        def price(n):
            return physical(n, rec["strides"], rec["granule"])

        for mb in [0, delta] if delta else [0]:
            budget = max(0, allowed + mb * (1 << 20))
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


def require(ok, why):
    if not ok:
        raise ValueError(f"断连与重试复查失败，{why}")


def cancellation(front, core, cut, retry):
    """Cross the process boundary by internal ID, never by log index or slot."""
    old, new = cut["uid"], retry["uid"]
    require(old != new and cut["key"] == retry["key"], "应当是同一外部名下的两次提交")
    sent = [e["i"] for e in select(front, "sending_abort") if old in e["uids"]]
    returned = [e["i"] for e in select(front, "abort_return") if old in e["uids"]]
    require(
        sent and returned and cut["i"] < sent[0] < returned[0] < retry["i"],
        "未见首次提交、发送撤销、发送返回、重试的完整顺序",
    )
    lines = [e["i"] for e in select(front, "sse") if e["case"] == "cut"]
    disconnected = [
        e["i"] for e in select(front, "http_disconnect") if e["case"] == "cut"
    ]
    require(
        lines
        and disconnected
        and cut["i"] < lines[0] <= lines[-1] < disconnected[0] < sent[0],
        "需要看到首次交付、断连和撤销，旧流断开后不得继续交付",
    )

    # A processed message can be a duplicate. Find the actual removal.
    cancels = [e for e in select(core, "cancel") if old in e["uids"]]
    removed = [
        e for e in cancels if old in e["before"]["active"] and old not in e["active"]
    ]
    require(len(removed) == 1, "需要观察到一次旧请求从核心活动集合移除")
    cancel = removed[0]
    for e in cancels:
        print(
            e["i"], "撤销旧请求", e["before"]["free"], "→", e["free"], "槽", e["slots"]
        )
        if e["i"] > cancel["i"]:
            require(
                old not in e["active"] and e["free"] == e["before"]["free"],
                "重复撤销改变了空闲块数或恢复了旧请求",
            )
    print("撤销时空闲块增量", cancel["free"] - cancel["before"]["free"])

    return cancel


def confirmations(core, old, new, cancel):
    """A result may be empty. It must still close the original decision."""
    ids = {old, new}
    # Only the scheduled event records which requests belong to a decision.
    scheduled = [e["seq"] for e in select(core, "scheduled")]
    require(scheduled == list(range(1, len(scheduled) + 1)), "调度决定号缺失或重复")
    tracked = {
        e["seq"] for e in select(core, "scheduled") if ids.intersection(e["counts"])
    }
    pending, submitted, finished = {}, set(), set()
    late = []
    for e in core:
        kind, seq = e["event"], e.get("seq")
        if kind == "scheduled" and seq in tracked:
            require(seq not in pending and seq not in finished, f"决定 {seq} 重复安排")
            require(
                old not in e["counts"] or e["i"] < cancel["i"], "移除后仍安排旧请求"
            )
            pending[seq] = set(e["counts"])
        elif kind == "submit" and seq in tracked:
            require(seq in pending, f"决定 {seq} 没有等待提交的安排")
            require(seq not in submitted, f"决定 {seq} 重复提交")
            submitted.add(seq)
        elif kind == "confirmed":
            owners = {item[0] for item in e["items"]}
            require(seq not in finished, f"决定 {seq} 重复确认")
            if seq not in pending:
                require(not owners.intersection(ids), f"决定 {seq} 含无来源的输出")
                continue
            require(seq in submitted, f"决定 {seq} 未提交就确认")
            batch = pending.pop(seq)
            require(owners <= batch, f"决定 {seq} 把输出交给批外请求")
            if old in batch and e["i"] > cancel["i"]:
                require(old not in owners, f"决定 {seq} 在撤销后仍为旧请求确认输出")
                late.append(e)
            finished.add(seq)
            print(e["i"], "确认", seq, e["items"], "槽", e["slots"])
    require(not pending, f"缺少决定 {sorted(pending)} 的确认，空结果也应记录")

    return late


def delivery(front, core, old, retry, reopen):
    new = retry["uid"]

    def items(rows, event, uid):
        return [x for r in select(rows, event) for x in r["items"] if x[0] == uid]

    # A packet sent before removal may still arrive after the front end closed.
    seen = items(front, "received", old)
    require(
        seen and seen == items(core, "confirmed", old)[: len(seen)],
        "旧流收到的词元与撤销前的确认不符",
    )
    reply = items(core, "confirmed", new)
    require(
        reply and reply == items(front, "received", new),
        "未见重试输出，或确认与前端收到的编号、词元和结束原因不一致",
    )
    tokens = [token for _, part, _ in reply for token in part]
    require(tokens and reply[-1][2] in ("length", "stop"), "重试缺少词元或终止原因")
    if reply[-1][2] == "length":
        require(len(tokens) == retry["limit"], "重试长度与生成上限不符")
    lines = [e for e in select(front, "sse") if e["case"] == "retry"]
    done = [e for e in select(front, "http_done") if e["case"] == "retry"]
    require(
        lines
        and len(done) == 1
        and retry["i"] < lines[0]["i"] <= lines[-1]["i"] < done[0]["i"]
        and all(line["key"] + "-0" == retry["key"] for line in lines)
        and all(line["reason"] is None for line in lines[:-1])
        and lines[-1]["reason"] == reply[-1][2],
        "重试流未完整交付",
    )
    print("重试", new, tokens, reply[-1][2])

    # The companion DELTA run uses the same prompt. Compare the decoded
    # string only when the model actually selected the same sequence.
    require(
        reopen["ids"] == retry["ids"] and reopen["kind"] == "DELTA",
        "重试文本参照的输入或返回方式错误",
    )
    reference = [e for e in select(front, "yield") if e["case"] == "reopen"]
    require(reference and reference[-1]["finished"], "缺少完整的重开输出参照")
    parts = [e["choices"][0] for e in reference]
    generated = [token for part in parts for token in part["ids"]]
    require(
        generated
        == [
            token
            for _, ids, _ in items(front, "received", reopen["uid"])
            for token in ids
        ],
        "重开参照的输出编号不完整",
    )
    if generated != tokens:
        print("重试与重开参照的生成编号不同，未用该参照验证 HTTP 文本。")
        return
    text = "".join(line["text"] for line in lines)
    require(
        text == "".join(part["text"] for part in parts),
        "重试的 HTTP 文本与相同编号的重开输出不符",
    )
    print("重试文本与重开输出相同", repr(text))


def check_retry(front, core, cut, retry, reopen):
    old, new = cut["uid"], retry["uid"]
    cancel = cancellation(front, core, cut, retry)
    late = confirmations(core, old, new, cancel)
    delivery(front, core, old, retry, reopen)

    # A different valid interleaving may never expose early reuse.
    slot = cancel["before"]["slots"].get(old)
    reuse = next(
        (
            e
            for e in select(core, "runner_return")
            if e["i"] > cancel["i"]
            and new in e["counts"]
            and slot is not None
            and e["slots"].get(new) == slot
        ),
        None,
    )
    overlap = [e["seq"] for e in late if reuse and reuse["i"] < e["i"]]
    print("撤销后确认的旧决定", [e["seq"] for e in late])
    if overlap:
        print("观察到槽位提前复用", slot, "事件", reuse["i"], "早于旧决定确认", overlap)
    else:
        print("本次未观察到槽位提前复用，不能用它证明重试先于旧决定确认。")


def streams(root):
    front = events(root, "stream")
    core = events(root, "stream", "core")
    labels = {}
    for r in front:
        if r["event"] == "begin":
            case = r["case"]
        elif r["event"] == "send":
            labels[case] = r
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
    check_retry(front, core, labels["cut"], labels["retry"], labels["reopen"])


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
