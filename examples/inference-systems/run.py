"""Run from the extracted examples/inference-systems directory."""

import argparse
import json
from pathlib import Path

from engine.rows import layout, plan_rows, selected
from checks.contract import checked
from checks.events import inspect

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def show_request(trace, limit, chunk, stop):
    print("回读 Qwen2.5-0.5B CPU 记录，未加载权重")
    print(trace["text"]["prompt"], trace["prompt"])
    suffix = trace["reference_scores"]["log_p"][len(trace["prompt"]) - 1 :]
    print("参考续文", trace["text"]["reference"], "log p", round(sum(suffix), 6))
    if not 1 <= limit <= len(trace["calls"]) or chunk < 1:
        raise ValueError("choose 1..4 outputs and a positive chunk size")
    known, outputs, sent = trace["prompt"].copy(), [], 0
    past = 0
    for i, call in enumerate(trace["calls"][:limit], 1):
        ids = known[past:]
        rows = [["A", past + j, t] for j, t in enumerate(ids)]
        if call["plan"]["rows"] != rows or call["projected"] != [len(rows) - 1]:
            raise ValueError("unexpected continuation input")
        past = len(known)
        token = call["next_ids"]["A"]
        outputs.append(token)
        known.append(token)
        final = i == limit or token == stop
        delivery = []
        if i - sent >= chunk or final:
            delivery = outputs[sent:]
            sent = i
        print(
            f"调用 {i} 输入 {ids} 选出 {token} 已知 {len(known)} "
            f"KV {past} 已交付 {sent} 本次交付 {delivery}"
        )
        if final:
            break
    if outputs != trace["generated"][: len(outputs)]:
        raise ValueError("wrong tokens")
    print("结束", "命中停止编号" if outputs[-1] == stop else "达到上限")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="task", required=True)
    request = commands.add_parser("request", help="replay the saved Qwen forward calls")
    request.add_argument("--limit", type=int, default=4)
    request.add_argument("--chunk", type=int, default=1)
    request.add_argument("--stop", type=int)
    for task in ("rows", "mixed", "stream"):
        sub = commands.add_parser(task)
        if task == "stream":
            sub.add_argument("--mode", choices=["single", "merge", "cancel"], default="single")
        else:
            sub.add_argument("--reverse", action="store_true")
            sub.add_argument("--b", choices=["both", "next", "score", "short"], default="both")
        sub.add_argument(
            "--planner",
            nargs=argparse.REMAINDER,
            help="place last, followed by your own trusted program and its arguments",
        )
    commands.add_parser("check", help="replay the saved delivery events without PyTorch")
    schedule = commands.add_parser(
        "schedule", help="chapter 16: plan, run and inspect three requests"
    )
    schedule.add_argument("--pages", type=int, default=5)
    schedule.add_argument("--arrival", type=int, default=4)
    schedule.add_argument(
        "--policy", choices=["wait", "reserve", "evict"], default="evict"
    )
    schedule.add_argument(
        "--model",
        action="store_true",
        help="compute the tiny model instead of using saved answers",
    )
    schedule.add_argument("--save", type=Path)
    args = p.parse_args()
    if args.task == "schedule":
        from engine.teaching import simulate

        if args.pages < 1 or args.arrival < 0:
            p.error("expected positive page count and nonnegative arrival")
        result = simulate(args.pages, args.policy, args.arrival, args.model)
        for state, event in zip(result.get("decisions", []), result["rounds"]):
            print("time", state["at"], "completion order without eviction", state["order"])
            print("evict", event["evict"], "blocks", event["blocks"])
            print("rows", event["rows"], "emit", event["emit"], "free", event["free"])
        if args.save:
            with args.save.open("x") as out:
                json.dump(result["rounds"], out, indent=2)
        if result["status"] == "finished":
            if args.model:
                print("B score", result["scores"], "model error", result["max_error"])
            else:
                print("B score events (use --model for log probability)", result["scores"])
            print("finished", result["summary"])
        elif result["status"] == "stalled":
            print("stalled", result["decisions"][-1])
        else:
            print("rejected", result["name"])
        return
    if args.task == "request":
        return show_request(read("results/qwen.json"), args.limit, args.chunk, args.stop)
    if args.task == "check":
        case = read("cases/streams.json")
        for mode in ("single", "merge", "cancel"):
            log = read(f"results/{mode}.json")
            summary = inspect(case, log)
            if log["summary"] != summary:
                raise ValueError("summary differs")
            print(mode, summary["A"])
        return
    if args.planner == []:
        p.error("supply a trusted command after --planner")
    planner = plan_rows if args.planner is None else args.planner
    if args.task == "stream":
        from engine.service import run

        case = read("cases/streams.json")
        result = run(case, planner, args.mode)
        result["summary"] = inspect(case, result)
    else:
        case = read("cases/three.json")
        if args.reverse:
            case["order"].reverse()
        b = case["requests"]["B"]
        if args.b == "next":
            b["score"] = []
        if args.b in ("score", "short"):
            b["next"] = False
        if args.b == "short":
            b["input"] = b["input"][:1]
        if args.task == "rows":
            plan = checked(planner, case)
            result = dict(plan=plan, layout=layout(plan), project=selected(plan))
        else:
            from engine.mini import compare

            result = compare(case, planner)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
