"""Check the distributed records without PyTorch. Full tensors require a fresh run."""

from pathlib import Path
from argparse import ArgumentParser
import json
import math
from itertools import combinations
import struct


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def verify_move(r):
    n = len(r["prompt"])
    layers, h, d = r["layers"], r["heads"], r["dim"]
    assert (n, layers, h, d) in [(27, 28, 8, 128), (9, 2, 4, 4)]
    vocab = 151936 if n == 27 else 17

    def valid(tokens):
        return all(type(x) is int and 0 <= x < vocab for x in tokens)

    assert all(type(x) is int for x in (layers, h, d))
    assert valid(r["prompt"]), "prompt range"
    unit = 2 * d * 4 * layers
    assert r["sent"] == [len(range(1 - i, n, 2)) * (h // 2) * unit for i in range(2)]
    assert r["reserved"] == [16 * h * unit] * 2, "pool"
    assert r["duplicate"] == [0, 0, h]
    expected = []
    for j in range(n, n + 3):
        side = j % 2
        local_page, slot = divmod(j // 2, 4)
        page = [[2, 0, 3, 1], [1, 3, 0, 2]][side][local_page]
        expected.append([j, side, page, slot])
    assert all(type(i) is int for entry in r["writes"] for i in entry)
    assert sorted(r["writes"]) == expected, "writes"
    labels = r["tokens"]
    assert labels["free"] == labels["fixed"] == labels["heads"]
    assert sorted(labels) == ["duplicate", "fixed", "free", "heads"]
    assert len(r["steps"]) == 4 and all(len(x) == 4 for x in labels.values())
    assert all(valid(ids) for ids in labels.values()), "token range"
    print("sent bytes", r["sent"], "writes", expected, "free", labels["free"])
    extra = 0
    for j, s in enumerate(r["steps"]):
        assert type(s["length"]) is int and s["length"] == n + j, "length"
        assert valid(s["greedy"])
        if j == 0:
            # Four runs, three distribution records (free and fixed coincide).
            assert len(set(s["greedy"])) == 1, "prefill choices"
            assert s["tp"] == s["cp"] == s["fault_dense"], "prefill TV"
            assert (
                s["same_prefix"] == s["fault"] == s["fault_tp"] == 0
            ), "prefill layout"
            assert "traffic" not in s
        else:
            assert len(s["traffic"]) == 2
            step = 0
            for rank, measured in enumerate(s["traffic"]):
                local = sum(i % 2 == rank for i in range(n + j))
                assert local <= 16
                # Each KV head serves two query heads in both models.
                assert measured == dict(
                    new_kv=int((n + j - 1) % 2 != rank) * (h // 2) * unit,
                    query=h * d * 4 * layers,
                    answer=h * (d + 1) * 4 * layers,
                    ordered=local * h * unit,
                    heads_cache=(n + j) * (h // 2) * unit,
                ), "traffic"
                step += sum(measured[k] for k in ("new_kv", "query", "answer"))
            print("step", j, "extra sent bytes", step)
            extra += step
        # Order: independent dense, TP, correct migration, damaged migration.
        distances = dict(
            zip(
                combinations(range(4), 2),
                (
                    s[k]
                    for k in (
                        "tp",
                        "cp",
                        "fault_dense",
                        "same_prefix",
                        "fault_tp",
                        "fault",
                    )
                ),
                strict=True,
            )
        )
        for value in distances.values():
            assert type(value) in (float, int) and 0 <= value <= 1
        for a, b, c in combinations(range(4), 3):
            short, mid, long = sorted(
                [distances[a, b], distances[a, c], distances[b, c]]
            )
            assert long <= short + mid + 1e-12, ("TV triangle", j, a, b, c)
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

    print("three steps", extra, "with migration", sum(r["sent"]) + extra)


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


def verify_stress(r):
    assert r["offsets"] == [0, 1024, 65536, 2**20, 2**22, 2**23, 2**24]
    assert r["pairs"] == [[1, 1], [1, 3], [1, -1], [1, -0.999]]

    def fp32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    for case, (kind, tail, tol) in zip(
        r["cases"],
        [
            ("float32", fp32(-0.999), 2e-7),
            ("float16", -0.9990234375, 5e-4),
            ("bfloat16", -1, 0.004),
        ],
        strict=True,
    ):
        assert case["dtype"] == "torch." + kind
        assert case["slots"] == (1 if kind == "float32" else 2)
        assert case["inputs"] == r["pairs"][:3] + [[1, tail]]
        ref = [(x + y) / 2 for x, y in case["inputs"]]
        assert case["relative"] == ref
        for shift, z, out in zip(
            r["offsets"], case["global_lse"], case["outputs"], strict=True
        ):
            assert abs(fp32(shift + math.log(2)) - z) <= 1e-7
            factor = 2 * math.exp(shift - z)
            for v, y in zip(ref, out, strict=True):
                assert math.isclose(y, v * factor, rel_tol=tol, abs_tol=1e-10)
            print(
                kind,
                "shift",
                shift,
                "LSE increment",
                z - shift,
                "kernel",
                out,
                "relative",
                ref,
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path, nargs="?")
    a = p.parse_args()
    if a.target:
        if a.target.is_dir():
            verify_routes([load(a.target / f"{k}.json") for k in range(2)])
        elif a.target.name == "stress.json":
            verify_stress(load(a.target))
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
        verify_stress(load(root / "stress.json"))
