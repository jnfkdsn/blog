"""Inspect a complete trace from this unit. Standard library only, Python 3.10+."""

from argparse import ArgumentParser
from pathlib import Path
from check import allocation, read

CASES = {
    "5": "chunk wide",
    "6": "chunk share together",
    "7": "share together",
    "8": "scores fifo window arrival protect",
    "9": "pressure late equal sweep1 sweep4 sweep7 cold extra margin strict loose",
}


def trace(root, name):
    events, error = read(root, name)
    aliases = {x["uid"]: x["name"] for x in events if x["event"] == "add"}
    return events, aliases, error


def view(events, kind):
    return [e for e in events if e["event"] == kind]


def progress(events, names):
    total = 0
    for d, o in zip(view(events, "decision"), view(events, "deliver"), strict=True):
        parts = []
        for uid, n in d["counts"].items():
            new = uid in d["new"]
            msg = d["new" if new else "delta"][uid]
            start = msg["start"]
            what = "整表" if new else "追加"
            parts.append(f"{names[uid]}[{start},{start+n}) {what}{msg['pages']}")
            total += n
        delivered = [r["name"] for r in o["items"]]
        print(d["t"], "  ".join(parts), "交付", delivered)
    print("模型输入合计", total, "行")


def mapping(events, names):
    for b in view(events, "inputs"):
        for i, uid in enumerate(b["uids"]):
            lo, hi = b["offsets"][i : i + 2]
            print(
                b["t"],
                names[uid],
                "表",
                b["tables"][i],
                "位置→槽",
                " ".join(f"{b['pos'][j]}→{b['slots'][j]}" for j in range(lo, hi)),
            )
    for a in view(events, "allocate"):
        if a["hit"]:
            r, w, _, _ = allocation(events[0], a)
            print(
                a["t"], names[a["uid"]], "命中页", a["hit"], "从空闲取回", r, "新页", w
            )


def reuse(events, names):
    for e in events:
        if e["event"] == "lookup":
            print(e["t"], names[e["uid"]], "允许复用", e["hit"], "命中页", e["pages"])
        if e["event"] == "settled":
            p = e["pool"]
            print(" 确认后", "引用", p["refs"], "页→键", p["keys"], "空闲", p["free"])


def score(events, names, error):
    runs = {k: [] for k in names}
    byname = {v: k for k, v in names.items()}
    reference = {}
    for e in events:
        if e["event"] == "prompt_logits":
            runs[e["uid"]].append(e["rows"])
        if e["event"] == "deliver":
            for out in e["items"]:
                if not out["scores"]:
                    continue
                k = out["name"]
                actual = {j: v for j, _, v in out["scores"]}
                if k == "Reference":
                    reference = actual
                deltas = {j: abs(v - reference[j]) for j, v in actual.items()}
                changed = [j for j, v in deltas.items() if v > 1e-5]
                print(
                    k,
                    "提示投影",
                    runs[byname[k]],
                    "计分目标",
                    min(actual),
                    "到",
                    max(actual),
                    "与完整重算相比，首个差值超过 1e-5 的位置",
                    changed[0] if changed else "无",
                    "最大绝对差",
                    f"{max(deltas.values()):.7g}",
                )
    print("同一前向与独立 log_softmax 的最大绝对差", f"{error:.7g}")


def order(events, names):
    probe = {}
    for e in events:
        if e["event"] == "probe":
            probe[e["uid"]] = e["estimate"]
        if e["event"] == "decision":
            for k, n in e["counts"].items():
                if names[k] == "Seed":
                    continue
                print(
                    e["t"],
                    names[k],
                    "排序探测",
                    probe.get(k, "—"),
                    "起点",
                    e["new"][k]["start"],
                    "输入",
                    n,
                )


def recovery(events, names, detail):
    last = 0
    previous = 0
    recompute = 0
    resumes = []
    for x in events:
        t, e = x["t"], x["event"]
        if detail and e == "lookup":
            print(t, names[x["uid"]], "查到", x["hit"], "项", x["pages"])
        if detail and e == "evict":
            print(t, "驱逐", x["page"], "号页，旧键", x["old"])
        if detail and e == "inputs":
            for i, uid in enumerate(x["uids"]):
                if names[uid] == "Q":
                    lo, hi = x["offsets"][i : i + 2]
                    print(
                        t,
                        "Q 设备输入",
                        f"[{x['pos'][lo]}, {x['pos'][hi-1]+1})",
                        "首项",
                        x["ids"][lo],
                        "写入槽",
                        x["slots"][lo],
                    )
        if detail and e == "allocate" and x["given"] is None:
            r, w, full, m = allocation(events[0], x)
            print(
                t,
                names[x["uid"]],
                "申请失败，空闲",
                len(x["before"]["free"]),
                "需要取回",
                r,
                "本轮新页",
                w,
                "完整输入新页",
                full if x["full"] else "未检查",
                "水位",
                m,
            )
        if e == "decision":
            if detail:
                print(
                    t,
                    "输入",
                    {names[k]: n for k, n in x["counts"].items()},
                    "决定后空闲",
                    x["pool"]["free"],
                )
            for k in x["preempted"]:
                if names[k] == "Q":
                    last = t
            for k, count in x["counts"].items():
                if names[k] != "Q":
                    continue
                start = (x["new"] | x["delta"])[k]["start"]
                # Count *all* positions previously input, even after several restarts.
                prefix = min(count, max(previous - start, 0))
                recompute += prefix
                previous = max(previous, start + count)
                if last and k in x["new"]:
                    resumes.append((last, t, start, count))
                    last = 0
        if detail and e == "deliver":
            for item in x["items"]:
                if item["name"] == "Q":
                    print(t, "Q 累计输出", item["ids"], "前端 cached", item["cached"])
    print("Q (抢占轮,恢复轮,起点,首批行数)", resumes, "累计重复行", recompute)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("chapter", choices=[*CASES, "all"])
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/schedule",
    )
    ap.add_argument("--case", help="only inspect a single recording from this chapter")
    ap.add_argument(
        "--detail",
        action="store_true",
        help="show individual admission attempts in chapter 9",
    )
    opt = ap.parse_args()
    selected = [
        (ch, tag)
        for ch, group in CASES.items()
        for tag in group.split()
        if opt.chapter in (ch, "all") and (not opt.case or tag == opt.case)
    ]
    if not selected:
        ap.error("choose a case from " + str(CASES))
    for ch, tag in selected:
        events, names, error = trace(opt.root, tag)
        print(f"\n第 {ch} 章 · {tag}")
        if ch == "5":
            progress(events, names)
        elif ch == "6":
            mapping(events, names)
        elif ch == "7":
            reuse(events, names)
        elif ch == "8" and tag == "scores":
            score(events, names, error)
        elif ch == "8":
            order(events, names)
        else:
            recovery(events, names, opt.detail)


if __name__ == "__main__":
    main()
