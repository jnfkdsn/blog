"""Read measured summaries with the Python standard library only."""

from argparse import ArgumentParser
import json
from pathlib import Path
from math import isclose, isfinite

import capacity


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def first_down(a, b, fault, mode, i, cut, width, h):
    """Check the last row of layer 0 in the small model."""
    x, y = a["first_down"], b["first_down"]
    for term, size in ((x, cut), (y, width - cut)):
        assert len(term["z"]) == size and all(map(isfinite, term["z"]))
        for key in ("partial", "residual", "result"):
            assert len(term[key]) == h and all(map(isfinite, term[key]))
    for j in range(h):
        u, v = x["partial"][j], y["partial"][j]
        a0, a1 = x["residual"][j], y["residual"][j]
        # The same first attention sum was delivered to both CPU ranks.
        assert a0 == a1, (mode, i, "residual replica", j, a0, a1)
        if fault == "skip":
            expected = a0 + u, a1 + v
        elif fault == "residual":
            both = (a0 + u) + (a1 + v)
            expected = both, both
        else:
            expected = a0 + (u + v), a1 + (u + v)
        for r, target in enumerate(expected):
            actual = (x, y)[r]["result"][j]
            assert isclose(actual, target, rel_tol=1e-5, abs_tol=2e-6), (
                mode,
                i,
                r,
                "result",
                j,
                actual,
                target,
            )


def check(result, layer=0):
    cfg = result["request"]
    assert cfg["model"] in ("fixture", "Qwen3-0.6B") and "free" in result
    real = cfg["model"] == "Qwen3-0.6B"
    cut, width = cfg["cut"], 3072 if real else 12
    assert type(cut) is int and 0 < cut < width, "invalid cut"
    layers, h, vocab, heads, d = (
        (28, 1024, 151936, 8, 128) if real else (2, 8, 17, 4, 4)
    )

    def valid_token(k):
        return type(k) is int and 0 <= k < vocab

    assert 1 <= len(cfg["prompt"]) <= 128 and all(map(valid_token, cfg["prompt"]))
    assert type(cfg["steps"]) is int and 1 <= cfg["steps"] <= 16
    assert cfg["fault"] in (None, "heads", "skip", "residual")
    assert ("fixed" in result) == ("audit" in result)
    if "audit" in result:
        oracle = result["audit"]["oracle"]["tokens"]
        assert len(oracle) == len(result["audit"]["steps"]) == cfg["steps"]
        assert all(map(valid_token, oracle))
    print(cfg["model"], cfg["fault"] or "normal", "prompt", len(cfg["prompt"]))
    for mode in ("free", "fixed"):
        if mode not in result:
            continue
        left, right = result[mode]
        assert [left["rank"], right["rank"]] == [0, 1]
        # Each interval is half-open. Check the declared split, not just the total.
        assert left["channels"] == [0, cut] and right["channels"] == [cut, width], (
            mode,
            "channels",
            left["channels"],
            right["channels"],
            cut,
            width,
        )
        assert left["kv_heads"] == [0, heads // 2] and right["kv_heads"] == [
            heads // 2,
            heads,
        ]
        assert left["vocabulary"] == [0, (vocab + 1) // 2] and right["vocabulary"] == [
            (vocab + 1) // 2,
            vocab,
        ]
        assert len(left["steps"]) == len(right["steps"]) == cfg["steps"]
        print(mode, "weight bytes", left["weight_bytes"], right["weight_bytes"])
        inputs = cfg["prompt"]
        for i, (a, b) in enumerate(zip(left["steps"], right["steps"], strict=True)):
            n = len(cfg["prompt"]) + i
            assert a["candidates"] == b["candidates"] and a["token"] == b["token"]
            for r, s in enumerate((a, b)):
                assert (
                    s["length"] == n
                    and s["input"] == inputs
                    and s["rows"] == len(inputs)
                )
                assert s["sum_calls"] == 1 + 2 * layers - (cfg["fault"] == "skip")
                rows = s["sum_calls"] * len(inputs)
                if cfg.get("last_only"):
                    rows -= 2 * (len(inputs) - 1)
                assert s["sum_input_bytes"] == rows * h * 4
                assert s["kv_bytes"] == n * layers * heads * d * 4
                assert s["one_cat_bytes"] == (2 * n * heads * d * 4 if i else 0)
                assert valid_token(s["token"]) and all(map(valid_token, s["input"]))
                assert len(s["candidates"]) == 2
                for proposal, shard in zip(s["candidates"], (left, right), strict=True):
                    value, idx = proposal
                    lo, hi = shard["vocabulary"]
                    assert isfinite(value) and valid_token(idx) and lo <= idx < hi
            assert a["token"] == max(a["candidates"], key=lambda x: (x[0], -x[1]))[1]
            if not real:
                first_down(a, b, cfg["fault"], mode, i, cut, width, h)
            if mode == "free":
                inputs = [a["token"]]
                print(
                    " n",
                    n,
                    "candidates",
                    [(round(v, 5), k) for v, k in a["candidates"]],
                    "->",
                    a["token"],
                )
            else:
                row = result["audit"]["steps"][i]
                assert (
                    len(row["layers"]) == layers
                    and row["length"] == n
                    and row["actual"] == a["token"]
                )
                for kind in ("actual", "oracle"):
                    first, second = row[kind + "_top2"]
                    assert (
                        valid_token(first) and valid_token(second) and first != second
                    )
                    choice = row["actual" if kind == "actual" else "expected"]
                    assert valid_token(choice) and first == choice
                assert 0 <= row["tv"] <= 1 and row["max_logit"] >= 0
                if row["margin"] > 2 * row["max_logit"]:
                    assert row["expected"] == row["actual"]
                inputs = [result["audit"]["oracle"]["tokens"][i]]
                assert inputs == [row["expected"]]
                print(
                    " n",
                    n,
                    "choice/ref",
                    row["actual"],
                    row["expected"],
                    "gap %.5g error %.5g TV %.5g"
                    % (row["margin"], row["max_logit"], row["tv"]),
                )
                if layer is not None:
                    print(
                        " layer",
                        layer,
                        "kv0 kv1 attn out",
                        " ".join(f"{x:.4g}" for x in row["layers"][layer]),
                    )


def main():
    base = Path(__file__).resolve().parent / "results"
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "case",
        nargs="?",
        default="qwen",
        help="fixture, qwen, heads, skip, residual, all, or result.json",
    )
    p.add_argument("--layer", type=int)
    a = p.parse_args()
    cases = (
        ["fixture", "qwen", "heads", "skip", "residual"]
        if a.case == "all"
        else [a.case]
    )
    for name in cases:
        data = read(Path(name) if name.endswith(".json") else base / (name + ".json"))
        if a.layer is not None and not 0 <= a.layer < (
            2 if data["request"]["model"] == "fixture" else 28
        ):
            p.error("layer outside model")
        check(data, a.layer)
    if a.case == "all":
        left, right = read(base / "layout.json")
        assert (
            [x + y for x, y in zip(left["partial"], right["partial"], strict=True)]
            == left["complete"]
            == right["complete"]
        )
        assert left["shard"] + right["shard"] == left["complete"]
        for n in ["1", "5"]:
            assert (
                left[n]["local"] + right[n]["local"]
                == left[n]["gathered"]
                == right[n]["gathered"]
            )
        capacity.main()


if __name__ == "__main__":
    main()
