"""Offline, standard library only. Inspect the supplied device evidence."""

import argparse
import json
from collections import Counter
from math import prod, ceil, exp
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parents[1] / "results" / "inflight"


def read(name):
    return json.loads((here / (name + ".json")).read_text(encoding="utf-8"))


def overlap(tracks):
    edges = []
    for name, events in tracks.items():
        for start, duration, _, _ in events:
            edges.extend([(start, name, 1), (start + duration, name, -1)])
    active = Counter()
    length = Counter()
    prev = min(edges)[0]
    for time, name, delta in sorted(edges):
        live = tuple(sorted(k for k, n in active.items() if n))
        length[live] += time - prev
        active[name] += delta
        prev = time

    def common(*names):
        return sum(t for k, t in length.items() if all(n in k for n in names))

    return [common(), length[()], common("in", "mm"), common("out", "mm"), common("in", "out")]


def lane():
    print("event / host median for 16 calls (ms) | profile (us): span, idle, H&C, D&C, H&D")
    for file in ("lane", "repeat"):
        for trial in read(file)["suites"]:
            print(file, trial["rows"])
            for name, data in trial["us"].items():
                trace = trial["trace"][name]
                print(
                    name,
                    *(round(median(a) / 1000, 3) for a in zip(*data)),
                    "|",
                    *(round(v, 1) for v in overlap(trace)),
                )
                active = sum(e[1] for track in trace.values() for e in track)
                print("sum of activity durations (us)", round(active, 1))
            for name in ("pair", "split"):
                diff = [
                    a[0] - b[0]
                    for a, b in zip(trial["us"][name], trial["us"]["ahead"], strict=True)
                ]
                print(
                    name,
                    "- ahead (event ms)",
                    round(median(diff) / 1000, 3),
                    "positive",
                    sum(d > 0 for d in diff),
                    "/",
                    len(diff),
                )


def rows():
    d = read("rows")["data"]
    for r in d["rows"]:
        offsets, ptr, blocks, last = r["layout"]
        take = [offsets[r["order"].index(n) + 1] - 1 for n in "CA"]
        pairs = []
        for i, n in enumerate(r["order"]):
            end = (ptr[i + 1] - ptr[i] - 1) * 16 + last[i]
            for p in range(end - (offsets[i + 1] - offsets[i]), end):
                pairs.append([blocks[ptr[i] + p // 16], p % 16])
        assert take == r["take"] and pairs == list(map(list, zip(*r["writes"])))
        print(r["order"], "take", take, "writes", pairs)
    for name in ("padded", "reordered", "bad"):
        t = d[name]
        print(
            name,
            "changed positions C,A",
            t["changed_positions"],
            "TV now then next",
            *[round(r["tv"], 6) for k in ("now", "next") for r in t[k]],
        )
    print("forced", d["feed"], "next A", d["bad"]["next"][1])


def walk(d, table, draws, stop=None):
    keep = [0]
    output = []
    for u in draws:
        i = keep[-1]
        a, b = d[table][i]["cuts"]
        token = d[table][i]["tokens"][0 if u < a else 1 if u < b else 2]
        output.append(token)
        options = [j for j, p in enumerate(d["parents"]) if p == i and d["nodes"][j] == token]
        if token == stop or not options:
            return dict(keep=keep, output=output, terminal=token == stop)
        keep.extend(options)
    raise ValueError("need more draws")


def tree():
    d = read("tree")["data"]
    for i, p in enumerate(d["parents"]):
        chain = [i]
        while p is not None and p >= 0:
            chain.append(p)
            p = d["parents"][p]
        assert sorted(chain) == [j for j, v in enumerate(d["mask"][i]) if v]
        if p is not None:
            assert d["pos"][i] == len(d["prompt"]) + len(chain) - 1
    reach = [1.0]
    for child, parent in enumerate(d["parents"][1:7], 1):
        row = d["law"][parent]
        k = row["tokens"].index(d["nodes"][child])
        cuts = [0, *row["cuts"], 1]
        reach.append(reach[parent] * (cuts[k + 1] - cuts[k]))
    print("expected visits by depth", 1, sum(reach[1:3]), sum(reach[3:]), "total", sum(reach))
    print("row 2 scores", d["row2"])
    for temp in (1, 2):
        z = sorted(d["row2"]["tree"], reverse=True)[:3]
        print("third mass T", temp, exp(z[2] / temp) / sum(exp(v / temp) for v in z))
    distributions = []
    for table in ("law", "single"):
        joint = Counter()

        def visit(i, seq, prob):
            row = d[table][i]
            cuts = [0] + row["cuts"] + [1]
            for token, a, b in zip(row["tokens"], cuts[:-1], cuts[1:], strict=True):
                child = next(
                    (j for j, p in enumerate(d["parents"]) if p == i and d["nodes"][j] == token),
                    None,
                )
                if child is None:
                    joint[seq + (token,)] += prob * (b - a)
                else:
                    visit(child, seq + (token,), prob * (b - a))

        visit(0, (), 1.0)
        lengths = Counter()
        for seq, v in joint.items():
            lengths[len(seq)] += v
        print(table, len(joint), "sequences", sorted(lengths.items()))
        distributions.append(joint)
    a, b = distributions
    print("one-round sequence TV", sum(abs(a[x] - b[x]) for x in set(a) | set(b)) / 2)
    print("wrong mask TV", *[round(x["tv"], 5) for x in d["damaged"]])
    for t in d["tests"]:
        result = walk(d, "law", t["draws"])
        assert result == t["trace"] == walk(d, "single", t["draws"])
        print(
            t["draws"],
            result,
            "successor TV selected, dense, between",
            *(round(t[k]["tv"], 6) for k in ("correct", "contiguous", "same_call")),
        )
    assert walk(d, "law", d["tests"][-1]["draws"], 6554) == d["stop"]
    print("stop", d["stop"])
    for k in ("law", "single"):
        print(k, "node 2", d[k][2], walk(d, k, d["counter"]["draws"]))


def mixed():
    d = read("mixed")
    for name, f in d["state"]["fields"].items():
        assert prod(f["shape"]) * 2 * f["count"] == f["size"]
        print(name, f["shape"], f["size"], "bytes")
    for name, t in d["state"]["trials"].items():
        print(name, t["before"], round(t["result"]["tv"], 6), "after", t["after"])
    for r in d["vision"]:
        _, h, w = r["grid"]
        count = h * w // 4
        tail = 4 + max(h, w) // 2 + 4
        assert count == r["features"][0] and tail == r["submitted"] + r["delta"] == r["next_pos"]
        assert list(zip(*r["coords"], strict=True)) == [
            (4, 4 + i // (w // 2), 4 + i % (w // 2)) for i in range(count)
        ]
        if "interleaved" in r:
            print("interleaved", r["interleaved"])
        print(r["pixels"], count, "features", r["submitted"], "inputs", "next", tail)
    router = read("router")
    for name, c in router["cases"].items():
        flat = sum(c["ids"], [])
        counts = Counter(flat)
        assert c["extent"] == sum(ceil(n / 16) * 16 for n in counts.values()) <= router["size"]
        assert sorted(j for j in c["order"] if j != 32) == list(range(32))
        for i, j in enumerate(c["order"]):
            assert j == 32 or flat[j] == c["blocks"][i // 16]
        if name == "reverse":
            old = sum(router["cases"]["different"]["ids"], [])
            print(
                "reusing old experts: mismatches",
                sum(a != b for a, b in zip(old, flat, strict=True)),
            )
        print(name, len(counts), "experts", c["extent"], "slots", c["blocks"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    funcs = {"17": lane, "18": rows, "19": tree, "20": mixed}
    ap.add_argument("chapter", nargs="?", choices=list(funcs))
    chapter = ap.parse_args().chapter
    for number, func in funcs.items():
        if chapter in (None, number):
            func()
