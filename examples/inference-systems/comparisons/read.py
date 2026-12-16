"""Reconstruct the synchronous vLLM 0.11.2 run without installing the engine."""

import json
import sys
from math import isfinite
from pathlib import Path


def require(value, why):
    if not value:
        raise ValueError(why)


def log_probs(values):
    return all(type(x) in (int, float) and isfinite(x) and x <= 0 for x in values)


def check_output(e, batch, previous, heads):
    """Check the input segment and both types of scores before accepting a new token."""
    name = e["name"]
    old_ids = previous["ids"] if previous else []
    i = batch["names"].index(name)
    lo, hi = batch["starts"][i : i + 2]
    expected = e["prompt"] + old_ids
    start = len(expected) - 1 if old_ids else 0
    require(
        batch["inputs"][lo:hi] == expected[start:]
        and batch["pos"][lo:hi] == list(range(start, len(expected))),
        f"wrong prefix for {name}",
    )
    require(
        e["ids"]
        and e["ids"][:-1] == old_ids
        and len(e["ids"]) == len(e["scores"])
        and log_probs(e["scores"]),
        "invalid cumulative output or scores",
    )
    prompt_scores = e["prompt_scores"]
    if name == "score":
        require(
            len(prompt_scores) == len(e["prompt"]) == 4
            and prompt_scores[0] is None
            and log_probs(prompt_scores[1:]),
            "missing or invalid prompt scores",
        )
    else:
        require(prompt_scores == [], "unexpected prompt scores")
    if previous:
        require(
            e["prompt"] == previous["prompt"]
            and prompt_scores == previous["prompt_scores"]
            and e["scores"][:-1] == previous["scores"],
            "changed cumulative snapshot",
        )
    # The first step for 'score' performs a separate projection for the prompt.
    expected_heads = [1, 3] if name == "score" and not previous else [len(batch["names"])]
    require(heads == expected_heads, "unexpected projection rows")
    return (
        f"{name}  positions {batch['pos'][lo:hi]}  row {hi - 1}  new {e['ids'][-1]}  heads {heads}"
    )


def read(events):
    require(events and events[0]["event"] == "engine", "missing engine")
    require(all(a["at_ns"] <= b["at_ns"] for a, b in zip(events, events[1:])), "clock went back")
    # These are the eight requests submitted by trace_vllm.py, with ignore_eos=True.
    limits = dict(first=3, warm=3, score=3, A=4, B=1, C=2, cancel=8, after=1)
    last, free, active, lines = {}, set(), set(), []
    counts, batch, heads, pending = None, None, [], set()
    cancelled = False
    for e in events[1:]:
        kind, name = e["event"], e.get("name")
        if kind in ("add", "plan", "cancel", "return"):
            require(counts is None and not pending, "unfinished synchronous step")
        if kind == "add":
            require(name in limits and name not in last, "unexpected request")
            require(
                e["count"] == limits[name] and e["score"] == (name == "score"), "request options"
            )
            last[name] = None
            active.add(name)
        elif kind == "plan":
            require(active and not active & free, "plan without live requests")
            counts = e["counts"]
        elif kind == "packed":
            require(counts is not None, "missing plan")
            batch, heads = e, []
            names, starts = batch["names"], batch["starts"]
            require(
                set(names) == set(counts) == active and len(names) == len(active), "batch members"
            )
            require(
                len(starts) == len(names) + 1
                and starts[0] == 0
                and starts[-1] == len(e["inputs"]) == len(e["pos"]),
                "segment length",
            )
            require(e["take"] == [n - 1 for n in starts[1:]], "generation rows")
            require(
                all(counts[r] == starts[i + 1] - starts[i] for i, r in enumerate(names)), "count"
            )
            pending, counts = set(names), None
        elif kind == "head":
            require(pending and len(pending) == len(batch["names"]), "projection outside execution")
            rows = e["inputs"][0]
            require(
                e["inputs"] == [rows, 896] and e["outputs"] == [rows, 151936], "projection shape"
            )
            heads.append(rows)
        elif kind == "free":
            require(name in active and name not in free, "unexpected cache release")
            if name == "cancel":
                require(
                    cancelled and active == {name} and not pending, "release before cancellation"
                )
            else:
                # The synchronous engine frees a finished request before returning its last output.
                n = len(last[name]["ids"]) if last[name] else 0
                require(name in pending and heads and n + 1 == limits[name], "premature release")
            free.add(name)
        elif kind == "output":
            require(name in pending, "unexpected or duplicate output")
            lines.append(check_output(e, batch, last[name], heads))
            finished = len(e["ids"]) == limits[name]
            require(
                e["done"] == ("length" if finished else None) and (name in free) == finished,
                "unexpected termination or release",
            )
            last[name] = e
            pending.remove(name)
            if finished:
                active.remove(name)
        elif kind == "cancel":
            require(
                not cancelled
                and active == {"cancel"}
                and last["cancel"]
                and len(last["cancel"]["ids"]) == 1,
                "cancel must follow one output",
            )
            cancelled = True
        elif kind == "return":
            require(
                cancelled and active == {"cancel"} and "cancel" in free and e["pending"] is False,
                "incomplete abort",
            )
            active.remove("cancel")
        else:
            raise ValueError(kind)
    require(
        not active
        and not pending
        and counts is None
        and free == set(limits)
        and last["first"]["ids"]
        == last["warm"]["ids"]
        == last["score"]["ids"]
        == last["A"]["ids"][:3]
        and cancelled,
        "unfinished or unexpected cases",
    )
    return lines


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1] / "results/vllm.json"
    )
    print(*read(json.loads(path.read_text())), sep="\n")
