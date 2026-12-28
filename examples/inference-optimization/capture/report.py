"""Read supplied records with Python's standard library. Does not run torch.compile."""
import argparse
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]/"results"
folder = root/"capture"


def load(name):
    doc = json.loads((folder/(name+".json")).read_text(encoding="utf-8"))
    return doc["data"] if name != "transfers" else doc


def show(c, verbose=False):
    if verbose:
        for i, g in enumerate(c["graphs"], 1):
            for key, code in g["fx"].items():
                print("图", i, key, "\n", code)
    print("交付", len(c["graphs"]), "执行", [x["run"] for x in c["records"]])


def tail(fx):
    q = load("qwen")
    t = q["tail"]
    assert q["schedule"] == json.loads((root/"model.json").read_text())["schedule"]
    show(t, fx)
    for row in t["records"]:
        print(row["label"], row["take"], "步长", row["stride"], "缩放", row["scale"],
              "新增", row["new"], "执行", row["run"],
              "TV", [round(v["tv"], 6) for v in row["versus_original"]])
    for entry in t["entries"]:
        print(entry["compile_id"], [s for s in entry["checks"]
                                    if "'take'" in s or "_MATCH: L['self'].scaled" in s])
    for mode in ("bridge", "keep"):
        test = load(mode)
        print(mode, "与首张图的 FX 文本相同", test["fx"] == [t["graphs"][0]["fx"]["root"]])
        for idx, report in enumerate(test["probe"], 1):
            print("第", idx, "轮", report.get("example"))
            print("较普通输出不同的分量", [x["changed"] for x in test["changes"][idx-1]])
            for key, counts in report.get("test", {}).items():
                print(" ", key, "与普通、编译结果相比",
                      [counts[k]["changed"] for k in ("vs_ref", "vs_compiled")])


def branch(fx):
    for case in load("branch-cpu"):
        print(case["name"], "fullgraph", case["full"], "scalar", case["capture_scalar"])
        if case["failure"]:
            print(case["failure"])
        else:
            show(case, fx)
            print([x["outputs"] for x in case["records"]])
    warm = load("warm")
    for name, activities in load("transfers").items():
        sizes = [size for op in activities for kind, size in op["copies"] if kind == 2]
        waits = [a["id"] for a in activities if "Synchronize" in a["api"]]
        print(name, "执行", warm["records"][name]["run"], "D2H 字节", sizes, "主机等待关联号", waits)


def shapes(fx):
    spec = load("shapes")
    for name, case in spec["cases"].items():
        print(name, [(r["n"], r["b"]) for r in case["records"]])
        show(case, fx)
        if fx:
            for entry in case["entries"]:
                print(entry["compile_id"], *entry["checks"], sep="\n  ")
    for frame in load("width"):
        print("历史长度 dynamic =", frame["dynamic"])
        show(frame, fx)
        for row in frame["records"]:
            print(row["lengths"], "容量", row["width"], "可见", row["seen"], "容量足够", row["legal"])
    print("限制为 2 时", [x["run"] for x in spec["budget"]])
    print("导出的适用域", load("domain")["multiples"]["calls"])
    print("筛选", spec["counts"][0])
    show(spec["counts"][1], fx)
    for item in spec["counts"][1]["records"]:
        print(item["ids"], "→", item["values"])


def state(fx):
    data = load("effects")
    for name in ("put", "wrong"):
        case = data[name]
        print(case["schema"], case["opcheck"])
        for path in (case, case["pruned"]):
            print("节点", path["fx"][0]["names"], "当前", path["current"], "后继", path["later"])
            if fx:
                print(path["fx"][0]["fx"]["root"])
    exp = data["export"]
    print(exp["functional"]["signature"], exp["old"], "→", exp["new"])
    if fx:
        print(exp["raw"]["code"], exp["functional"]["code"], exp["module"], sep="\n")
    q = load("qwen")["attention"]
    show(q, fx)
    print("首层读取与 FA2", [v["versus_fa2"] for v in q["records"]])
    print("丢弃首轮更新，次轮各行变化", q["discard"])


if __name__ == "__main__":
    parts = {"4": tail, "5": branch, "6": shapes, "7": state}
    parser = argparse.ArgumentParser()
    parser.add_argument("chapter", nargs="?", choices=parts)
    parser.add_argument("--fx", action="store_true")
    args = parser.parse_args()
    for key, fn in parts.items():
        if args.chapter in (None, key):
            print("第", key, "章")
            fn(args.fx)
