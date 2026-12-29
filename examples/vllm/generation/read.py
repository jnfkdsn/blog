"""Check the supplied short, greedy, single-rank vLLM traces (Python stdlib)."""

import argparse
import json
import math
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/generation"


def propose(seq):
    # Prefer the longest match, breaking ties in favour of the latest start.
    for n in (3, 2):
        for i in range(len(seq) - n - 1, -1, -1):
            if seq[i : i + n] == seq[-n:]:
                return (seq[i + n : i + n + 2] + [seq[-1]])[:2]
    return [seq[-1]] * 2


def verify(target, draft):
    for i, x in enumerate(draft):
        if x != target[i]:
            return draft[:i] + [target[i]]
    return draft + [target[-1]]


def replay(tag, x, detail=False):
    inputs = x["inputs"]
    events = x["events"]

    def order(event, step):
        return events.index([event, step])

    delivered = {u: [] for u in inputs}
    returned = {u: [] for u in inputs}
    hits = {}
    last = {}
    for e in events:
        if e[0] == "lookup":
            hits[e[1]] = e[2]
            assert e[2] == len(e[3]) * 16
        if e[0] == "return":
            returned[e[1]].extend(e[2])
    ended = set()
    if "probe" in inputs:
        assert inputs["probe"]["ids"] == inputs["A"]["ids"] + [16, 17, 18]
    nrows = 0
    assert x["free"] == x["info"]["pool"] - 1
    for n, r in enumerate(x["steps"], 1):
        if not r["counts"]:
            assert not r["raw"]
            continue
        d = r["device"]
        cu, starts = d["cu"], d["starts"]
        assert cu[0] == starts[0] == 0 and len(d["take"]) == cu[-1]
        assert set(d["names"]) == set(r["counts"])
        assert starts[-1] == len(d["ids"]) == len(d["positions"]) == len(d["writes"])
        if "probe" not in d["names"]:
            nrows += starts[-1]
        mask = r.get("mask")
        needed = [u for u in r["counts"] if u not in ended and inputs[u]["regex"]]
        assert needed == (mask["names"] if mask else [])
        if mask:
            assert len(mask["allowed"]) == len(needed) * (
                3 if "speculative_config" in x["options"] else 1
            )
            stride = len(mask["allowed"]) // len(mask["names"])
            assert order("forward", n) < order("mask", n) < order("sample", n)
            if r["wait"]:
                assert order("forward", n) < order("confirm", n - 1) < order("mask", n)
        for i, u in enumerate(d["names"]):
            a, b = starts[i : i + 2]
            j, k = cu[i : i + 2]
            q = b - a
            assert q == r["counts"][u]
            assert k - j == 1 + len(r["scheduled"].get(u, []))
            assert d["take"][j:k] == list(range(b - (k - j), b))
            pos = d["positions"][a:b]
            assert pos == list(range(pos[0], pos[0] + q))
            assert d["writes"][a:b] == [
                d["tables"][i][p // 16] * 16 + p % 16 for p in pos
            ]
            if u in last:  # includes a step already launched when its predecessor stops
                end, prev, last_draft = last[u]
                assert (pos[0], d["ids"][a]) == (end, prev)
                drafts = d["ids"][a + 1 : b]
                assert drafts == last_draft[: q - 1]
            else:
                assert pos[0] == hits[u]
                assert (
                    d["ids"][a:b][: len(inputs[u]["ids"]) - pos[0]]
                    == inputs[u]["ids"][pos[0] :]
                )
                # A full hit except for the final prompt item can be padded.
                drafts = [-1] * (k - j - 1)
            if mask and u in mask["names"]:
                off = mask["names"].index(u) * stride
                assert mask["history"][u] == delivered[u]
                assert mask["drafts"].get(u, []) == drafts
                for t, ids in enumerate(mask["allowed"][off : off + k - j]):
                    z = j + t
                    if inputs[u]["regex"] == "123456789":
                        # Argmax alone would miss a mask which allowed extra digits.
                        allowed = 16 + len(delivered[u]) + t
                        prefix = drafts[:t]
                        legal = all(
                            v == 16 + len(delivered[u]) + h
                            and v not in inputs[u]["stop"]
                            for h, v in enumerate(prefix)
                        )
                        assert ids == (
                            "*"
                            if not legal
                            else [] if allowed in inputs[u]["stop"] else [allowed]
                        )
                    if ids == "*":
                        assert d["kept"][z] == 151936
                    else:
                        assert d["kept"][z] == len(ids)
                        if ids:
                            assert d["masked"][z] in ids
                        else:
                            assert tag == "conflict" and r["sent"][u][1] == "error"
            elif mask:
                assert d["masked"][j:k] == d["unmasked"][j:k]
            raw = r["raw"][u]
            target = d.get("masked", d["unmasked"])[j:k]
            assert verify(target, drafts) == d["sampled"][i] == raw
            assert len(raw) == d["valid"][i]
            reject = len(drafts) + 1 - len(raw)
            assert reject == d["rejected"][i]
            end = pos[0] + q - reject
            assert end == d["after"][i] and raw[-1] == d["last"][i]
            next_pair = d["proposed"][i] if "proposed" in d else []
            last[u] = end, raw[-1], next_pair
            assert (u in r["sent"]) == (u not in ended)
            if u not in r["sent"]:
                assert u not in r.get("publish", {}) and u not in r["before"]
                if detail:
                    print(n, u, "retired; ignored", raw)
                continue
            sent, reason = r["sent"][u]
            if reason != "None":
                ended.add(u)
            expected = raw[: inputs[u]["limit"] - len(delivered[u])]
            for idx, item in enumerate(expected):
                if item in inputs[u]["stop"]:
                    expected = expected[: idx + 1]
                    assert reason == "stop"
                    break
            assert sent == expected
            assert reason == (
                "error"
                if tag == "conflict" and u == "A" and n == 2
                else (
                    "stop"
                    if sent[-1] in inputs[u]["stop"]
                    else (
                        "length"
                        if len(delivered[u]) + len(sent) == inputs[u]["limit"]
                        else "None"
                    )
                )
            )
            if next_pair:
                assert propose(inputs[u]["ids"] + delivered[u] + raw) == next_pair
            delivered[u].extend(sent)
            before = r["before"][u]
            pub = r["publish"][u]
            after = pub["state"]
            assert (
                after["known"]
                == before["known"] + len(sent)
                == len(inputs[u]["ids"]) + len(delivered[u])
            )
            assert after["steps"] == before["steps"] - int(
                x["options"]["async_scheduling"]
            )
            assert after["flight"] == before["flight"] - q
            assert after["computed"] == before["computed"] - reject - (
                len(raw) - len(sent)
            )
            assert after["pending"] == max(0, before["pending"] - reject - len(raw))
            assert (
                pub["limit"]
                == after["computed"] - after["flight"]
                == end - (len(raw) - len(sent))
            )
            assert pub["limit"] == len(inputs[u]["ids"]) + len(delivered[u]) - 1
            if detail:
                print(
                    f"{n:2} {u:6} slot {d['slots'][i]} query {a}:{b} logits {j}:{k}",
                    "draft",
                    drafts,
                    "target",
                    target,
                    "raw",
                    raw,
                    "sent",
                    sent,
                    reason,
                    "next",
                    end,
                    "publish",
                    pub["limit"],
                )
    assert ended == set(inputs)
    assert returned == delivered
    rounds = [r for r in x["steps"] if r["counts"] and "probe" not in r["counts"]]
    print(
        "forwards", len(rounds), "logits", sum(len(r["device"]["take"]) for r in rounds)
    )
    print(
        tag,
        "query rows (except probe)",
        nrows,
        "outputs",
        delivered,
        "probe hit",
        hits.get("probe", "-"),
    )
    return delivered


def kernels(data):
    for s in data["samples"]:
        p, q = ([Fraction(x) for x in s[k]] for k in ("p", "q"))
        keep = [min(a, b) for a, b in zip(p, q)]
        loss = 1 - sum(keep)
        residual = [(a - k) / loss for a, k in zip(p, keep)]
        table = s["draft_by_output"]
        n = s["trials"]
        # Expected joint law. Impossible cells must remain exactly empty.
        for i, row in enumerate(table):
            assert sum(row) == n * q[i]
            for j, value in enumerate(row):
                prob = (keep[i] if i == j else 0) + (q[i] - keep[i]) * residual[j]
                if prob == 0:
                    assert not value
                assert (
                    abs(value - n * prob)
                    < 6 * (float(n * prob * (1 - prob)) ** 0.5) + 1
                )
        assert s["kept"] == sum(table[i][i] for i in range(3))
        print(
            "keep",
            str(1 - loss),
            s["kept"],
            "/",
            n,
            "output counts",
            list(map(sum, zip(*table))),
        )
    for b in data["budget"]:

        def scores(a):
            return sorted([(7 / 8, 0), (21 / 32, 0), (a, 1), (a / 2, 1)], reverse=True)

        old = [p for p, _ in scores(0.75)]
        gains = list(accumulate(old, initial=2))
        rate = [n / c for n, c in zip(gains, b["cost_curve"])]
        extra = rate.index(max(rate))
        rows = [1, 1]
        for _, req in scores(b["current_a"])[:extra]:
            rows[req] += 1
        assert extra == b["extra"] and rows == b["rows"] and sum(rows) == b["total"]
        print(
            "gains/cost", [round(x, 4) for x in rate], "budget", extra, "rows B,A", rows
        )


def compare_drafters(d, study):
    for kind, result in study.items():
        expanded = kind == "standalone"
        starts = [0]
        for i, (a, b) in enumerate(zip(d["starts"], d["starts"][1:])):
            valid = b - d["rejected"][i]
            # Slice the useful prefix independently of the padding value.
            ids = d["ids"][a:valid] + [d["last"][i]]
            positions = d["positions"][a:valid]
            if expanded:
                positions = positions + [positions[-1] + 1]
            else:
                ids = ids[1:]
            lo = starts[-1]
            hi = lo + len(ids)
            assert result["ids"][lo:hi] == ids
            assert result["positions"][lo:hi] == positions
            assert result["final"][i] == hi - 1
            assert result["seq_lens"][i] == d["positions"][b - 1] + 1 + expanded
            starts.append(lo + b - a + expanded)
        assert result["starts"] == starts
        print(kind, "starts", starts, "sample at", result["final"])


def calibrated(batch, data):
    # Rebuild only labels reachable along the accepted prefix.
    assert batch["slots"] == data["slots"]
    seen = [0, 0]
    successes = [0, 0]
    for n, rejected in zip(batch["valid"], batch["rejected"], strict=True):
        a = max(n - 1, 0)
        for j in range(a + int(rejected > 0)):
            seen[j] += 1
            successes[j] += int(j < a)
    assert data["observed"] == seen == [3, 2] and successes == [2, 1]
    assert data["fit_count"] == 1 and data["interval"] == 100
    assert data["before_fit"] == [n * (data["interval"] - 1) for n in seen]
    assert data["remaining"] == [0, 0]

    def check(p, q):
        assert abs(p - q) < 1e-5, (p, q)

    def sigmoid(x):
        return 1 / (1 + math.exp(-x))

    for i, prob in enumerate(data["q"]):
        assert sorted(prob) == [0.25, 0.75]
        u = max(prob)
        f = math.log(u / (1 - u))
        initial = sigmoid(0.5 * f - 0.2)
        for j in range(2):
            check(data["features"][i][j], f)
            check(data["before"][i][j], initial)
            check(data["gradient"][j], successes[j] - seen[j] * initial)
            check(
                data["after"][i][j], sigmoid(data["slope"] * f + data["intercepts"][j])
            )
    assert len(data["q"]) == len(batch["slots"])
    assert data["after"][0][0] > initial > data["after"][0][1]
    print(
        "accepted / observed",
        list(zip(successes, seen)),
        "predictions",
        data["before"][0],
        "->",
        data["after"][0],
    )


def country(load):
    test = load("histories")
    ids = test["inputs"]
    assert ids["Germany"]["ids"][:-1] == ids["France"]["ids"][:-1]
    city = load("cities")
    r1, r2 = city["steps"][1:3]
    assert r1["device"]["writes"][-1] == r2["device"]["writes"][0]
    assert r1["device"]["ids"][-1] == ids["Germany"]["ids"][-1]
    assert r2["device"]["ids"][0] == ids["France"]["ids"][-1]
    assert set([9856, 9625]) <= set(r1["mask"]["allowed"][1])
    x = test["steps"][0]["device"]
    for prob, tv in [
        (x["period_prob"], x["country_tv"]),
        (
            [r1["device"]["period_prob"][-1], r2["device"]["period_prob"][0]],
            r2["device"]["tv_after_country"],
        ),
    ]:
        assert abs(prob[1] - prob[0]) <= tv + 1e-6 and 0 <= tv <= 1
        print("P(period)", prob, "TV", tv)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chapter", choices=["28", "29", "30", "all"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--detail", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("Enable assertions (omit -O).")

    def load(tag):
        return json.loads((a.root / (tag + ".json")).read_text())

    tags = []
    if a.chapter in ("all", "28"):
        lex = load("lexicon")
        assert (
            lex["validated"] == lex["restored"] == [17]
            and lex["trial"] == [18]
            and lex["with_stop"] == []
        )
        for i, ids in enumerate(lex["word"]):
            print(i, [lex["pieces"][str(j)] for j in ids])
            if i < 2:
                assert load("mixed")["steps"][i]["mask"]["allowed"][0] == ids
        tags += [
            "mixed",
            "plain",
            "sync",
            "async",
            "branch",
            "conflict",
            "stop",
            "limit",
        ]
    if a.chapter in ("all", "29"):
        kernels(load("kernels"))
        country(load)
        calibrated(load("async")["steps"][1]["device"], load("confidence"))
        for case, pair in load("shift").items():
            compare_drafters(load(case)["steps"][1]["device"], pair)
        tags += [
            "forced",
            "histories",
            "cities",
            "direct",
            "async",
            "sync",
            "branch",
            "open",
        ]
    if a.chapter in ("all", "30"):
        tags += [
            "plain",
            "sync",
            "async",
            "limit",
            "repeat",
            "stop",
            "conflict",
            "open",
            "cities",
            "direct",
        ]
    outputs = {}
    for tag in dict.fromkeys(tags):
        x = load(tag)
        outputs[tag] = replay(tag, x, a.detail)
        if "probe" in x["inputs"]:
            (hit,) = [e[2] for e in x["events"] if e[:2] == ["lookup", "probe"]]
            assert hit == (0 if tag in ("limit", "stop", "conflict") else 16)
    if "branch" in outputs:
        strict, relaxed = (load(k)["steps"][1] for k in ("async", "branch"))
        for step, allowed, sent in [
            (strict, [17], [17]),
            (relaxed, [17, 24], [24, 18, 19]),
        ]:
            mask = step["mask"]
            assert mask["drafts"]["C"] == [24, 18]
            assert mask["allowed"][3 * mask["names"].index("C")] == allowed
            assert step["sent"]["C"][0] == sent
    if "cities" in outputs:
        assert outputs["cities"]["Paris"] == [6722, 315, 9625, 13]
    if "forced" in outputs:
        assert outputs["forced"]["Paris"] == [6722, 315, 220, 50170]
    for tag, ref in [("plain", "async"), ("sync", "async"), ("cities", "direct")]:
        if tag in outputs:
            assert outputs[tag] == outputs[ref]
    if a.chapter in ("all", "30"):
        for name in ("direct", "cities", "plain", "sync", "async", "open"):
            batches = [
                r
                for r in load(name)["steps"]
                if r["counts"] and "probe" not in r["counts"]
            ]
            print(name, "inputs, logits, delivered")
            for i, r in enumerate(batches, 1):
                print(
                    i,
                    sum(r["counts"].values()),
                    len(r["device"]["take"]),
                    sum(len(pair[0]) for pair in r["sent"].values()),
                )
    print("checked", len(outputs), "runs")


if __name__ == "__main__":
    main()
