"""Offline, standard library only. Inspect the supplied device evidence."""

import argparse
import json
from collections import Counter
from math import prod, ceil, exp, isclose
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parents[1] / "results" / "inflight"


def read(name):
    path = here / (name + ".json")
    if name == "repeat" and not path.is_file():
        path = here / "second/lane.json"
    return json.loads(path.read_text(encoding="utf-8"))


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


def residence(tracks, n, rows):
    """Both copy streams are FIFO in lane.py. Do not zip copies to kernel events."""
    for k in ("in", "out"):
        events = tracks[k]
        assert len(events) == n and len({e[2] for e in events}) == 1
        assert all(dt > 0 and size == rows * 2048 * 2 for _, dt, _, size in events)
        assert all(a[0] + a[1] <= b[0] + 0.002 for a, b in zip(events, events[1:]))
    # Kernels are submitted in batch order, possibly several per projection.
    # A missing compute track is not evidence of zero overlap.
    kernels = tracks["mm"]
    assert len(kernels) >= n and len({k[2] for k in kernels}) == 1
    assert all(k[1] > 0 for k in kernels)
    assert all(a[0] + a[1] <= b[0] + 0.002 for a, b in zip(kernels, kernels[1:]))
    pending = iter(kernels)
    intervals = []
    for h, d in zip(tracks["in"], tracks["out"], strict=True):
        # Check for a distinct ordered kernel inside each copy pair. This
        # does not infer the exact batch ownership of every intermediate kernel.
        first = h[0] + h[1]
        kernel = next((k for k in pending if k[0] + 0.002 >= first), None)
        assert kernel is not None and kernel[0] + kernel[1] <= d[0] + 0.002
        intervals.append((h[0], d[0] + d[1]))
    times = sorted({t for pair in intervals for t in pair})
    span = times[-1] - times[0]
    dist = Counter()
    for t, next_t in zip(times, times[1:]):
        dist[sum(a <= t < b for a, b in intervals)] += next_t - t
    total = sum(b - a for a, b in intervals)
    assert isclose(total, sum(k * v for k, v in dist.items()))
    assert isclose(span, overlap(tracks)[0])
    print(
        "mean ms in flight",
        round(total / n / 1000, 6),
        "batches/s",
        round(n * 1e6 / span, 2),
        "mean in flight",
        round(total / span, 6),
        "ms by occupancy",
        {k: round(v / 1000, 5) for k, v in sorted(dist.items())},
    )


def lane():
    print("event / host median for 16 calls (ms) | profile (us): span, idle, H&C, D&C, H&D")
    for file in ("lane", "repeat"):
        for trial in read(file)["suites"]:
            print(file, trial["rows"])
            for name, data in trial["us"].items():
                trace = trial["trace"][name]
                print(name)
                residence(trace, trial["calls"], trial["rows"])
                print(
                    "event / host | activity",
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
    assert [r["order"] for r in d["rows"]] == ["CA", "A_C", "C_A"]
    assert d["feed"] == [882, 11]
    requests = {}
    for r in d["rows"]:
        offsets, ptr, blocks, last = r["layout"]
        take = [offsets[r["order"].index(n) + 1] - 1 for n in "CA"]
        pairs, positions = [], []
        assert len(offsets) == len(ptr) == len(last) + 1 == len(r["order"]) + 1
        assert ptr[0] == offsets[0] == 0 and offsets[-1] == len(r["ids"]) and ptr[-1] == len(blocks)
        # In this experiment the four pages are private. A keeps its original page 2.
        assert len(set(blocks)) == len(blocks) and set(blocks) <= set(range(4))
        assert blocks[ptr[r["order"].index("A")]] == 2
        for i, n in enumerate(r["order"]):
            end = (ptr[i + 1] - ptr[i] - 1) * 16 + last[i]
            assert 1 <= last[i] <= 16 and ptr[i] < ptr[i + 1]
            seq = r["ids"][offsets[i] : offsets[i + 1]]
            start = end - len(seq)
            assert seq and start == (16 if n == "A" else 0)
            assert requests.setdefault(n, seq) == seq
            for p in range(start, end):
                positions.append(p)
                pairs.append([blocks[ptr[i] + p // 16], p % 16])
        assert positions == r["positions"], (r["order"], "logical positions")
        assert take == r["take"] and pairs == list(map(list, zip(*r["writes"], strict=True)))
        if "_" in r["order"]:
            assert pairs[offsets[r["order"].index("_") + 1] - 1] == r["tail"]
            assert pairs[take[1]] == r["target"] != r["tail"]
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
    # Four vs six rows can change floating-point results. The injected
    # write takes place after projection, so fault vs safe six rows cannot.
    for name in ("padded", "reordered"):
        for step in ("now", "next"):
            assert len(d[name][step]) == 2
            assert all(0 <= row["tv"] < 0.02 for row in d[name][step])
    assert len(d["bad"]["now"]) == len(d["bad"]["next"]) == 2
    for row in d["bad"]["now"]:
        same(row)
    assert d["bad"]["changed_positions"] == [[], [16]]
    assert d["bad"]["next"][0]["tv"] == 0 and d["bad"]["next"][1]["tv"] > 1e-5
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


def check_scores(d, i):
    # Only the union of the observed top threes was exported, not the full vocabulary.
    selected = d[f"row{i}"]
    assert sorted(set(d["law"][i]["tokens"] + d["single"][i]["tokens"])) == selected["tokens"]
    for table, field in (("law", "tree"), ("single", "direct")):
        row = d[table][i]
        scores = dict(zip(selected["tokens"], selected[field], strict=True))
        ranked = [scores[token] for token in row["tokens"]]
        assert ranked == sorted(scores.values(), reverse=True)[:3]
        values = [exp((s - ranked[0]) / 2) for s in ranked]
        for j, cut in enumerate(row["cuts"], 1):
            assert isclose(cut, sum(values[:j]) / sum(values))
        print(table, "node", i, "scores", ranked, "cuts", row["cuts"])


def shared_draw(a, b):
    # Integrate disagreement across the two sets of intervals. TV compares token masses.
    def token(row, u):
        return row["tokens"][sum(u >= edge for edge in row["cuts"])]

    edges = sorted({0, 1, *a["cuts"], *b["cuts"]})
    different = 0
    delta = Counter()
    for left, right in zip(edges, edges[1:]):
        x, y = token(a, left), token(b, left)
        width = right - left
        if x != y:
            different += width
            delta[x] -= width
            delta[y] += width
    return different, sum(abs(d) for d in delta.values()) / 2


def tree():
    d = read("tree")["data"]
    assert d["parents"] == [-1, 0, 0, 1, 1, 2, 2, None]
    for i, p in enumerate(d["parents"]):
        chain = [i]
        while p is not None and p >= 0:
            chain.append(p)
            p = d["parents"][p]
        assert sorted(chain) == [j for j, v in enumerate(d["mask"][i]) if v]
        if p is not None:
            assert d["pos"][i] == len(d["prompt"]) + len(chain) - 1
    for table in ("law", "single"):
        assert len(d[table]) == 7
        for r in d[table]:
            a, b = r["cuts"]
            assert 0 < a < b < 1 and len(set(r["tokens"])) == len(r["tokens"]) == 3
    for i in (2, 3):
        check_scores(d, i)
        print(i, "shared-draw mismatch, TV", shared_draw(d["law"][i], d["single"][i]))
    for name in ("counter", "boundary"):
        test = d[name]
        results = [walk(d, k, test["draws"]) for k in ("law", "single")]
        assert results == test["results"], (name, "sampling results")
        print(name, test["draws"], results)
    for change, allowed in (
        ("mask", {2, 5, 6}),
        ("padding", {7}),
        ("sibling", {1, 3, 4}),
        ("restored", set()),
    ):
        detail = d["interventions"][change]
        assert set(detail["logits"]) <= allowed and set(detail["kv"]) <= allowed
        if change == "padding":
            assert detail == {"logits": [7], "kv": [7]}
        print(change, "recorded changes", detail)
    assert [i for i, row in enumerate(d["damaged"]) if row["changed"]] == d["interventions"][
        "mask"
    ]["logits"]
    for i in (0, 1, 2):
        assert d["nodes"][2 * i + 1 : 2 * i + 3] == d["single"][i]["tokens"][:2]
    print("row 2 scores", d["row2"])
    for temp in (1, 2):
        z = sorted(d["row2"]["tree"], reverse=True)[:3]
        print("third mass T", temp, exp(z[2] / temp) / sum(exp(v / temp) for v in z))
    distributions, last = [], {}
    for table in ("law", "single"):
        reach = [1.0]
        for child, parent in enumerate(d["parents"][1:7], 1):
            row = d[table][parent]
            cuts = [0, *row["cuts"], 1]
            prob = dict(zip(row["tokens"], [b - a for a, b in zip(cuts, cuts[1:])], strict=True))
            # Children were chosen before the tree pass. A candidate can now have zero mass.
            reach.append(reach[parent] * prob.get(d["nodes"][child], 0.0))
        print(
            table,
            "expected visits by depth",
            1,
            sum(reach[1:3]),
            sum(reach[3:]),
            "total",
            sum(reach),
        )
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
                    key = seq + (token,)
                    assert last.setdefault(key, i) == i
                    joint[key] += prob * (b - a)
                else:
                    visit(child, seq + (token,), prob * (b - a))

        visit(0, (), 1.0)
        assert isclose(sum(joint.values()), 1)
        lengths = Counter()
        for seq, v in joint.items():
            lengths[len(seq)] += v
        assert isclose(sum(k * v for k, v in lengths.items()), sum(reach))
        print(table, len(joint), "sequences", sorted(lengths.items()))
        distributions.append(joint)
    a, b = distributions
    # Group each completed sequence once, even if its two prefix probabilities differ.
    parts = Counter()
    for seq, i in last.items():
        parts[i] += abs(a[seq] - b[seq]) / 2
    print("one-round sequence TV", sum(parts.values()), "by final node", sorted(parts.items()))
    print("wrong mask TV", *[round(x["tv"], 5) for x in d["damaged"]])
    for t in d["tests"]:
        result = walk(d, "law", t["draws"])
        assert result == t["trace"] == t["direct"] == walk(d, "single", t["draws"])
        print(
            t["draws"],
            result,
            "successor TV selected, dense, between",
            *(round(t[k]["tv"], 6) for k in ("correct", "contiguous", "same_call")),
        )
    trial = d["tests"][-1]
    assert walk(d, "law", trial["draws"], trial["trace"]["output"][1]) == d["stop"]
    print("stop", d["stop"])


def same(metric):
    assert metric["changed"] == 0 and metric["tv"] == 0 and metric["top"][0] == metric["top"][1]


def mixed():
    d = read("mixed")
    for name, f in d["state"]["fields"].items():
        assert prod(f["shape"]) * 2 * f["count"] == f["size"]
        print(name, f["shape"], f["size"], "bytes")
    for name, t in d["state"]["trials"].items():
        if name in ("repair both", "shift one"):
            same(t["result"])
            assert not any(t["after"].values())
        print(name, t["before"], round(t["result"]["tv"], 6), "after", t["after"])
    assert len(d["vision"]) == 3
    for idx, r in enumerate(d["vision"]):
        time, h, w = r["grid"]
        assert time == 1 and r["pixels"] == [16 * h, 16 * w]
        assert h % 2 == w % 2 == 0
        count = h * w // 4
        tail = 4 + max(h, w) // 2 + 4
        assert r["submitted"] == count + 8 and r["forced"] == 220
        assert count == r["features"][0] and tail == r["submitted"] + r["delta"] == r["next_pos"]
        assert list(zip(*r["coords"], strict=True)) == [
            (4, 4 + i // (w // 2), 4 + i % (w // 2)) for i in range(count)
        ]
        if idx == 1:
            swap = r["interleaved"]
            assert swap["deltas"] == [r["delta"], d["vision"][0]["delta"]]
            assert swap["implicit"] == r["wrong_next"]
            same(swap["explicit"])
            print("interleaved", swap)
        if idx == 2:
            p = r["padding"]
            assert p["extra"] == 48 - r["submitted"]
            same(p["current"])
            for k in ("together", "split"):
                result = p[k]
                before = result["before"]
                assert before["keys"] == before["values"] == 0
                assert (
                    0
                    < before["recurrent_states"]
                    <= d["state"]["fields"]["recurrent_states"]["count"]
                )
                assert 0 < before["conv_states"] <= d["state"]["fields"]["conv_states"]["count"]
                assert result["cropped"]["tv"] > 0 and result["cropped"]["changed"] > 0
                same(result["repaired"])
                assert result["cropped"]["top"][1] == result["repaired"]["top"][1]
                print(k, "recorded zero-row intervention", result)
        print(r["pixels"], count, "features", r["submitted"], "inputs", "next", tail)
    router = read("router")
    for name, c in router["cases"].items():
        assert len(c["ids"]) == 8 and all(len(row) == len(set(row)) == 4 for row in c["ids"])
        flat = sum(c["ids"], [])
        counts = Counter(flat)
        assert c["extent"] == sum(ceil(n / 16) * 16 for n in counts.values()) <= router["size"]
        assert len(c["order"]) == c["extent"] == len(c["blocks"]) * 16
        assert len(c["blocks"]) <= router["grid"]
        assert Counter(c["blocks"]) == {e: ceil(n / 16) for e, n in counts.items()}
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
    ap.add_argument("--dir", type=Path, default=here, help="use only files from a new capture")
    args = ap.parse_args()
    here, chapter = args.dir, args.chapter
    if not __debug__:
        ap.error("checks require running without -O")
    for number, func in funcs.items():
        if chapter in (None, number):
            func()
