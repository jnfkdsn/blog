"""Read measured summaries with the Python standard library only."""

from argparse import ArgumentParser
import json
from pathlib import Path
from math import isclose, isfinite

import capacity


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def check(result, layer=0):
    cfg = result["request"]
    real = cfg["model"] == "Qwen3-0.6B"
    layers, h, vocab, heads, d = (
        (28, 1024, 151936, 8, 128) if real else (2, 8, 17, 4, 4)
    )
    print(cfg["model"], cfg["fault"] or "normal", "prompt", len(cfg["prompt"]))
    for mode in ("free", "fixed"):
        if mode not in result:
            continue
        left, right = result[mode]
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
                value, idx = s["candidates"][r]
                lo, hi = result[mode][r]["vocabulary"]
                assert isfinite(value) and lo <= idx < hi
            assert a["token"] == max(a["candidates"], key=lambda x: (x[0], -x[1]))[1]
            if not real:
                x, y = a["first_down"], b["first_down"]
                for j in range(h):
                    left_term, right_term = x["partial"][j], y["partial"][j]
                    z = x["residual"][j]
                    if cfg["fault"] == "skip":
                        expected = z + left_term, z + right_term
                    else:
                        both = (
                            (2 if cfg["fault"] == "residual" else 1) * z
                            + left_term
                            + right_term
                        )
                        expected = both, both
                    for t, u in zip((x, y), expected, strict=True):
                        assert isclose(t["result"][j], u, rel_tol=1e-5, abs_tol=2e-6)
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
