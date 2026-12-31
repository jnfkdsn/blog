"""Audit compact records with Python alone. Run pipeline.py to compare tensors."""

import json
from itertools import accumulate
from math import isclose, log
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def pair(root):
    rows = [read(root / f"{j}.json") for j in (0, 1)]
    pair_records(rows)


def pair_records(rows):
    assert len(rows) == 2
    normalized = []
    for i in range(1, 6):
        x = [i + 2, 1 - i, i + 2, 1]
        scale = (sum(v * v for v in x) / len(x) + 1e-6) ** -0.5
        normalized.append([scale * v for v in x])
    pooled = normalized[:2] + [[sum(column) / 3 for column in zip(*normalized[2:])]]
    for rank, r in enumerate(rows):
        seq = r["sequence"]
        before = seq["before_norm"]
        assert before["part"] == [
            [i, 1, 0, -1] if rank == 0 else [0, -i, 2, 1] for i in range(1, 6)
        ], "part"
        owners = range(4 * rank, min(4 * rank + 4, 5))
        for key in ("reduced", "residual", "u"):
            assert len(before[key]) == len(owners)
        for j, k in enumerate(owners):
            reduced = [
                a + b
                for a, b in zip(
                    *(w["sequence"]["before_norm"]["part"][k] for w in rows),
                    strict=True,
                )
            ]
            residual = [2, 0, k + 1, 1]
            assert before["reduced"][j] == reduced, "reduced"
            assert before["residual"][j] == residual, "residual"
            assert before["u"][j] == [a + b for a, b in zip(reduced, residual)], "u"
        for ref, observed in zip(normalized, seq["rows"], strict=True):
            assert all(
                isclose(x, y, abs_tol=1e-6) for x, y in zip(ref, observed, strict=True)
            )
        control = seq["collinear"]
        assert sorted(control) == ["missing", "no_rank1", "own", "repeated"]
        assert all(0 <= v < 1e-6 for v in control.values())
        print(
            "rank",
            rank,
            "before RMSNorm",
            before["u"],
            "collinear max errors",
            seq["collinear"],
        )
        assert r["sequence"]["counts"] == [1, 1, 3]
        assert r["sequence"]["ids"] == [[0, 1, 2, 2], [2, -1, -1, -1]][rank]
        for ref, observed in zip(pooled, r["sequence"]["mean"], strict=True):
            assert all(
                isclose(x, y, abs_tol=1e-6) for x, y in zip(ref, observed, strict=True)
            )
        assert len(r["arrival"]) == 4
        last = 0
        for start, end in r["arrival"]:
            assert last <= start <= end
            last = end
        s = r["sample"]
        assert s["top"] == [[0, 4], [5, 4]] and s["selected"] == [4, 5]
        assert s["u"] == [0.6, 0.3]
        assert all(
            isclose(lp, log(v))
            for lp, v in zip(s["target_logp"], [1 / 3, 1 / 2], strict=True)
        )
        assert s["mass"] == [[1.75, 1.25], [0.0, 2.0]]
        weights = ([4, 2, 0, 1, 4, 0, 1, 0], [0, 0, 0, 0, 1, 2, 0, 1])[rank]
        assert all(
            isclose(w / sum(weights), p)
            for w, p in zip(weights, s["prob"], strict=True)
        )
        target = [4, 5][rank]
        assert isclose(log(s["prob"][target]), s["target_logp"][rank])
        choice = next(
            i for i, p in enumerate(accumulate(s["prob"])) if p > s["u"][rank]
        )
        assert choice == s["selected"][rank]
        e = r["empty"]
        assert e["real"] == [3, 0][rank]
        assert e["real"] + e["padding"] == e["bucket"] == 4
        assert e["received"] == [[10], [12, 14]][rank]
        assert e["result"] == [[10, 112, 114], []][rank]
        print("rank", rank, "sample", choice, "target logp", s["target_logp"][rank], e)
    for i, (a, b) in enumerate(zip(*(r["arrival"] for r in rows), strict=True)):
        enter = max(a[0], b[0])
        # Same host and clock. A blocking CPU sum needs both contributions.
        assert enter <= min(a[1], b[1]), "arrival"
        print(
            "step",
            i,
            "late",
            int(b[0] > a[0]),
            "gap ms",
            abs(a[0] - b[0]) / 1e6,
            "calls ms",
            [(y - x) / 1e6 for x, y in [a, b]],
            "end after last entry ms",
            (max(a[1], b[1]) - enter) / 1e6,
        )


def check(report):
    half = report["split"]
    assert report["ranks"] in ([[0, 1], [2, 3]], [[0, 2], [1, 3]])
    assert (half, report["width"], report["vocab"]) == {
        "qwen": (14, 1024, 151936),
        "fixture": (1, 8, 17),
    }[report["model"]]
    assert len(report["stage_bytes"]) == 2 and all(
        len(pair) == 2 for pair in report["stage_bytes"]
    )
    prompt = {k: list(v) for k, v in report["prompt"].items()}
    assert {k: len(v) for k, v in prompt.items()} == dict(A=33, B=7, C=1, D=1, E=1)
    assert all(0 <= t < report["vocab"] for v in prompt.values() for t in v)
    active = [("AB", "DE"), ("BC", "DE"), ("BC", "DE")]
    lengths = {"A": 32, "B": 6}
    seq = [4 * half + 1, 4 * half]
    deliveries = []
    assert len(report["messages"]) == 6 and report["peak_pending"] == 2
    independent = report["independent"]
    for key in ("kv_rel", "hidden_rel"):
        assert 0 <= independent[key] < 0.003, key
    assert 0 <= independent["logit_abs"] < float("inf")
    print(report["model"], report["ranks"], "vs dense", independent)
    for i, ev in enumerate(report["messages"]):
        t, b = divmod(i, 2)
        assert (ev["step"], ev["batch"]) == (t, b)
        keys = active[t][b]
        assert ev["rows"] == [f"{r}:{lengths.get(r,0)}" for r in keys]
        assert ev["inputs"] == [prompt[r][-1] for r in keys]
        assert len(ev["selected"]) == 2
        for r, y in zip(keys, ev["selected"]):
            assert 0 <= y < report["vocab"]
            lengths[r] = lengths.get(r, 0) + 1
            if r != "A":
                prompt[r].append(y)
                deliveries.append([r, lengths[r], y])
        assert ev["lengths"] == lengths
        assert len(ev["seq"]) == len(ev["repair_seq"]) == len(ev["dense_tv"]) == 2
        assert all(0 <= tv < 0.001 for tv in ev["dense_tv"])
        for g in range(2):
            start = seq[g]
            seq[g] += 4 * half + 1 + 2 * g
            assert ev["seq"][g] == [start, seq[g]]
            extra = (4 * half + 1 - g) if t == 2 else 0
            assert ev["repair_seq"][g] == [start + extra, seq[g] + extra]
        print(
            t,
            b,
            ev["rows"],
            ev["inputs"],
            "->",
            ev["selected"],
            "TP",
            ev["seq"],
            "repair",
            ev["repair_seq"],
        )
    assert (
        max(max(e["dense_tv"]) for e in report["messages"])
        == report["independent"]["tv"]
    )
    print("FP32 sum error", report["row_sum_error"])
    assert report["delivered"] == deliveries
    for s, pair_bytes in enumerate(report["stage_bytes"]):
        for lane, local in enumerate(pair_bytes):
            vocab_rows = (report["vocab"] + 1 - lane) // 2
            table = vocab_rows * report["width"] * 4
            layer, kv = (30 * 2**20 + 9216, 4096) if half == 14 else (2208, 64)
            assert local["weights"] == table + half * layer + s * report["width"] * 4
            assert local["kv"] == sum(lengths.values()) * half * kv
    assert len(report["comparisons"]) == 8
    for i, row in enumerate(report["comparisons"]):
        t = 1 + i // 4
        j = i % 4 // 2
        mode = "repair" if i % 2 else "swap"
        assert (row["step"], row["mode"], row["req"]) == (t, mode, "BC"[j])
        state = report["messages"][2 * t]
        assert (
            row["clean"] == state["selected"][j] and row["token"] == state["inputs"][j]
        )
        restored = t == 2 and mode == "repair"
        expected = None if restored else (f"out{half-1}" if t == 1 else f"attn{half}")
        assert row["first"] == expected and (row["tv"] == 0) == restored
        assert 0 <= row["tv"] <= 1 and 0 <= row["winner"] < report["vocab"]
        assert (row["peak"] == 0) == restored
        if t == 2:
            assert row["key"] == row["value"] == 0
        else:
            assert row["key"] > 0 and row["value"] > 0
        if restored:
            assert row["winner"] == row["clean"]
        print(
            t, mode, row["req"], row["first"], "TV", row["tv"], "winner", row["winner"]
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.is_file():
            check(read(path))
        else:
            pair(path)
    else:
        root = Path(__file__).resolve().parent / "results"
        pair(root)
        check(read(root / "fixture.json"))
        a, b = read(root / "qwen.json"), read(root / "striped.json")
        check(a)
        assert a.pop("ranks") == [[0, 1], [2, 3]] and b.pop("ranks") == [[0, 2], [1, 3]]
        assert a == b
        print("same results after rank reassignment")
