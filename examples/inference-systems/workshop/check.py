"""Feed one JSON case at a time to a trusted program. No model dependencies."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

CASES = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))


def check(case, result):
    order, requests = case["order"], case["requests"]
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    for name in order:
        r = requests[name]
        for target in r["score"]:
            if target == 0 or target <= r["past"] or target > r["past"] + len(r["input"]):
                if (
                    result != {"missing": [name, target - 1]}
                    or type(result["missing"][1]) is not int
                ):
                    raise ValueError(f"{name} has no predictor for target {target}")
                return
    if set(result) != {"rows", "score", "next"}:
        raise ValueError("need rows, score, next")
    rows = result["rows"]
    if not isinstance(rows, list) or len(rows) != sum(len(v["input"]) for v in requests.values()):
        raise ValueError("wrong number of input rows")
    if not isinstance(result["next"], dict) or not isinstance(result["score"], list):
        raise ValueError("expected an object for next and array for score")
    names = []
    for name in order:
        names.extend([name] * len(requests[name]["input"]))
    seen = {r: 0 for r in order}
    for i, row in enumerate(rows):
        r = names[i]
        req = requests[r]
        if (
            not isinstance(row, list)
            or len(row) != 3
            or row[0] != r
            or any(type(x) is not int for x in row[1:])
            or row[1] != req["past"] + seen[r]
            or row[2] != req["input"][seen[r]]
        ):
            raise ValueError(f"wrong owner, position or token at row {i}")
        seen[r] += 1

    def source(i, name, pos):
        if type(i) is not int or not 0 <= i < len(rows) or rows[i][:2] != [name, pos]:
            raise ValueError(f"row {i} does not represent {name} at position {pos}")

    if set(result["next"]) != {r for r in order if requests[r]["next"]}:
        raise ValueError("unexpected or missing generation")
    for r, i in result["next"].items():
        source(i, r, requests[r]["past"] + seen[r] - 1)
    targets = [(r, t) for r in order for t in requests[r]["score"]]
    if len(targets) != len(result["score"]):
        raise ValueError("wrong number of scores")
    for item, (r, t) in zip(result["score"], targets):
        if (
            not isinstance(item, list)
            or len(item) != 3
            or item[:2] != [r, t]
            or type(item[1]) is not int
        ):
            raise ValueError("wrong scoring task or order")
        source(item[2], r, t - 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true")
    p.add_argument("--case", choices=CASES)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    cmd = args.command
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if not args.list and not cmd:
        p.error("use --list, or -- followed by your trusted program")
    for name, case in CASES.items():
        if args.case and name != args.case:
            continue
        if args.list:
            print(name, json.dumps(case, ensure_ascii=False))
            continue
        try:
            proc = subprocess.run(
                cmd, input=json.dumps(case), capture_output=True, text=True, check=True, timeout=10
            )
            check(case, json.loads(proc.stdout))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"FAIL {name}: {exc}", file=sys.stderr)
            if getattr(exc, "stderr", None):
                print(exc.stderr, file=sys.stderr)
            return 1
        print("PASS", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
