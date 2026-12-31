"""Check the distributed records without PyTorch. Full tensors require a fresh run."""

from pathlib import Path
from argparse import ArgumentParser
import json
import math


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def verify_move(r):
    n = len(r["prompt"])
    layers, h, d = r["layers"], r["heads"], r["dim"]
    assert (n, layers, h, d) in [(27, 28, 8, 128), (9, 2, 4, 4)]
    unit = 2 * d * 4 * layers
    assert r["sent"] == [len(range(1 - i, n, 2)) * (h // 2) * unit for i in range(2)]
    assert r["reserved"] == [16 * h * unit] * 2
    assert r["duplicate"] == [0, 0, h]
    expected = []
    for j in range(n, n + 3):
        side = j % 2
        local_page, slot = divmod(j // 2, 4)
        page = [[2, 0, 3, 1], [1, 3, 0, 2]][side][local_page]
        expected.append([j, side, page, slot])
    assert sorted(r["writes"]) == expected
    labels = r["tokens"]
    assert labels["free"] == labels["fixed"] == labels["heads"]
    assert sorted(labels) == ["duplicate", "fixed", "free", "heads"]
    assert len(r["steps"]) == 4 and all(len(x) == 4 for x in labels.values())
    print("sent bytes", r["sent"], "writes", expected, "free", labels["free"])
    for j, s in enumerate(r["steps"]):
        assert s["length"] == n + j
        assert s["greedy"] == [labels["heads"][j]] * 3 + [labels["duplicate"][j]]
        assert s["first"] == ("attn0" if j else None)
        assert all(0 <= s[k] < 0.001 for k in ("tp", "cp", "same_prefix"))
        assert all(0 <= s[k] < 0.003 for k in ("kv_rel", "hidden_rel"))
        assert 0 <= s["fault"] <= 1 and (s["fault"] > 0) == bool(j)
        print(
            "length",
            n + j,
            "greedy",
            s["greedy"],
            "TV vs TP, fault vs CP",
            s["same_prefix"],
            s["fault"],
        )


def verify_routes(rows):
    assert len(rows) == 2
    n = rows[0]["n"]
    s = prev = 0
    for r, row in enumerate(rows):
        seg = row["segment"]
        assert seg["inputs"] == [[2, 1, 3], [4, 5, 0]][r]
        assert seg["boundary"] == [s, prev, 1]
        matrix = seg["transfer"]
        assert matrix == [[8, 4, [18, 39][r]], [0, 0, [3, 0][r]], [0, 0, 1]]
        for x, end in zip(seg["inputs"], seg["states"], strict=True):
            s, prev = 2 * s + prev + x, x
            assert s == end
    assert s == 195
    assert 5 <= n <= 131072
    # Enumerate actual request and absolute position. Packed row is not a position.
    queries = [(0, i) for i in range(3, 10)] + [(1, i) for i in range(1, 6)]
    for r, x in enumerate(rows):
        assert x["rank"] == r and x["n"] == n
        assert x["replicated"] == n * 512 and x["stored"] == len(range(r, n, 2)) * 512
        for w, p in zip((16, 3, 1), x["packed"], strict=True):
            visible = [
                sum(0 <= i - k < w for k in range((10, 6)[req]))
                for req, i in queries[r * 6 : r * 6 + 6]
            ]
            assert p["window"] == w and visible == p["pairs"]
            assert len(p["errors"]) == 3 and all(0 <= v < 2e-6 for v in p["errors"])
            # Enumerate the head, row and key owners separately.
            jobs = [0, 0, 0]
            for row, (req, i) in enumerate(queries):
                for k in range(max(0, i - w + 1), i + 1):
                    for head in range(4):
                        jobs[0] += row // 6 == r
                        jobs[1] += (10 * req + k) % 2 == r
                        jobs[2] += head // 2 == r
            assert jobs == p["useful"]
            # Each exchange has equal cuts in the packed prefill experiment.
            q, kv, local = 6 * 4 * 8 * 4, 8 * 2 * 2 * 8 * 4, 6 * 4 * 9 * 4
            remote = [[kv], [q, local], [q // 2, kv // 2, q // 2]]
            assert p["exchanges"] == [
                [[b, 2 * b, 2 * b] for b in path] for path in remote
            ]
            print("rank", r, "width", w, "useful", jobs, "sent", list(map(sum, remote)))
        full, win = x["swapped"]
        assert 0 <= full < 1e-12 and 0.01 < win < math.inf
        for w, p in zip((n, 5, 1, 0), x["windows"], strict=True):
            assert p["window"] == w and p["visible"] == sum(
                t % 2 == r for t in range(n - w, n)
            )
            if w:
                assert 0 <= p["error"] < 2e-6
            else:
                assert p["error"] is None
        print(
            "rank",
            r,
            "visible pairs",
            x["packed"][0]["pairs"],
            "swap",
            x["swapped"],
            "MQA bytes",
            x["stored"],
        )


def verify_device(r):
    p = r["placement"]
    assert p["inputs"] == [0, 1, 4, 5, 8, 27, 28, 29, 30, 32]
    assert len(p["tests"]) == 6
    for i, t in enumerate(p["tests"]):
        stripe, rank = t["stripe"], t["rank"]
        assert (stripe, rank) == (1 << (i // 2), i % 2)
        order = [j for j in range(32) if j // stripe % 2 == rank]
        assert t["lengths"] == [sum(j < n for j in order) for n in p["inputs"]] + [0, 0]
        slots = [-1] * 32
        for k, pos in enumerate(order):
            slots[pos] = 4 * [[2, 0, 3, 1], [1, 3, 0, 2]][rank][k // 4] + k % 4
        assert slots == t["slots"]
    cases = r["merge"]
    for t, mode in zip(
        cases, [(1, 0, 1), (1, 1, 0), (1, 1, 1), (0, 0, 1)], strict=True
    ):
        assert (t["mask"], t["input_log2"], t["kernel_base_e"]) == mode
        e = t["max_by_row"]
        assert len(e) == 3 and all(0 <= x < math.inf for x in e)
    for t in cases[:2]:
        assert t["pad_zero"] and t["pad_neg_inf"]
        assert max(t["max_by_row"]) < 0.03 and 0 <= t["max_lse_error_vs_natural"] < 1e-5
    assert max(cases[2]["max_by_row"]) > 0.04 and cases[3]["max_by_row"][1] > 1
    assert not cases[3]["pad_zero"] and not cases[3]["pad_neg_inf"]
    print(
        r["device"],
        "peak delta",
        r["process_peak_delta"],
        [max(t["max_by_row"]) for t in cases],
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path, nargs="?")
    a = p.parse_args()
    if a.target:
        if a.target.is_dir():
            verify_routes([load(a.target / f"{k}.json") for k in range(2)])
        elif a.target.name == "device.json":
            verify_device(load(a.target))
        else:
            verify_move(load(a.target))
    else:
        root = Path(__file__).resolve().parent / "results"
        verify_routes([load(root / f"{k}.json") for k in range(2)])
        for label in ("fixture", "qwen"):
            verify_move(load(root / (label + ".json")))
        verify_device(load(root / "device.json"))
