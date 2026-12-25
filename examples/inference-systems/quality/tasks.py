"""Four sampled digits. A model knows the question, never the grading function."""
import json
import math
from pathlib import Path
from random import Random

RESULTS = Path(__file__).resolve().parents[1] / "results/quality"
CONTROL = (47, 68)
TREE = (44, 59)  # first fit task missed on trial 1 at T=1.15
DEMO = "27 * 52 = 1404\n65 * 81 = 5265\n42 * 39 = 1638\n"
TEMP = 2.5
NUM = 8


def prompt(a, b):
    return DEMO + f"{a} * {b} = "


def tasks():
    pairs = [(a, b) for a in range(32, 100) for b in range(a, 100)
             if (a, b) not in (CONTROL, (65, 81), (39, 42))]
    Random(4601).shuffle(pairs)
    return dict(fit=pairs[:256], dev=pairs[256:384], test=pairs[384:640])


def digits(scores, temp=TEMP):
    w = [math.exp((z - max(scores)) / temp) for z in scores]
    return [x / sum(w) for x in w]


def draw(a, b, k, pos, scores, temp=TEMP):
    u = Random(f"46-{a}-{b}-{k}-{pos}").random()
    p = digits(scores, temp)
    i = sum(sum(p[:j]) <= u for j in range(1, 10))
    return i, p[i]


def records(split, temp=TEMP):
    folder = RESULTS if temp == TEMP else RESULTS / "cool"
    assert json.loads((folder / "meta.json").read_text())["temperature"] == temp
    data = json.loads((folder / (split + ".json")).read_text())
    assert [tuple(t["factors"]) for t in data] == tasks()[split]
    for item in data:
        for k, candidate in enumerate(item["paths"]):
            s, logp = "", 0.
            for i, scores in enumerate(candidate["scores"]):
                assert len(scores) == 10 and all(map(math.isfinite, scores))
                d, p = draw(*item["factors"], k, i, scores, temp)
                s += str(d)
                logp += math.log(p)
            assert len(s) == 4 and candidate["answer"] == s
            candidate["logp"] = logp
        assert len(item["paths"]) == NUM
    return data


def grade(item, candidate):
    a, b = item["factors"]
    return int(candidate["answer"]) == a * b


def passes(item, candidate, modulus=9):
    a, b = item["factors"]
    return int(candidate["answer"]) % modulus == (a % modulus) * (b % modulus) % modulus


def pick(item, paths, method="check"):
    # Earlier sample wins an exact tie, including tied vote counts.
    if method == "vote":
        votes = [c["answer"] for c in paths]
        return max(paths, key=lambda c: votes.count(c["answer"]))
    if method == "score":
        return max(paths, key=lambda c: c["logp"])
    if method == "check":
        return max(paths, key=lambda c: (passes(item, c), c["logp"]))
    raise ValueError(method)
