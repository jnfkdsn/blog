"""Derive each source from the requested identity, not by reusing the planner."""

import json
import subprocess


def validate(case, plan):
    order, requests = case["order"], case["requests"]
    if set(plan) != {"rows", "next", "score"}:
        raise ValueError("expected rows, next, score")
    if len(plan["rows"]) != sum(len(requests[n]["input"]) for n in order):
        raise ValueError("wrong number of input rows")
    addresses = {}
    i = 0
    for name in order:
        req = requests[name]
        for offset, token in enumerate(req["input"]):
            pos = req["past"] + offset
            row = plan["rows"][i]
            if row != [name, pos, token] or any(type(x) is not int for x in row[1:]):
                raise ValueError(f"row {i} should be {name} position {pos}, token {token}")
            addresses[name, pos] = i
            i += 1
    want = {r for r in order if requests[r]["next"]}
    if set(plan["next"]) != want:
        raise ValueError("wrong recipients")
    for name in want:
        req = requests[name]
        pos = req["past"] + len(req["input"]) - 1
        got = plan["next"][name]
        if type(got) is not int or got != addresses[name, pos]:
            raise ValueError(f"{name} continuation needs its own last position {pos}")
    tasks = [(r, t) for r in order for t in requests[r]["score"]]
    if len(tasks) != len(plan["score"]):
        raise ValueError("missing or duplicate scores")
    for (r, target), item in zip(tasks, plan["score"]):
        if (r, target - 1) not in addresses:
            raise ValueError(f"{r} target {target} has no prediction row")
        if item != [r, target, addresses[r, target - 1]] or any(
            type(x) is not int for x in item[1:]
        ):
            raise ValueError(f"{r} target {target} needs position {target - 1}")


def checked(planner, case):
    if isinstance(planner, list):
        raw = subprocess.run(
            planner, input=json.dumps(case), capture_output=True, text=True, timeout=15, check=True
        )
        plan = json.loads(raw.stdout)
    else:
        plan = planner(**case)
    validate(case, plan)
    return plan
