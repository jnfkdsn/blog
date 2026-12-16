"""Reconstruct the synchronous vLLM 0.11.2 run without installing the engine."""

import json
import sys
from pathlib import Path


def require(value, why):
    if not value:
        raise ValueError(why)


def read(events):
    last, done, free, active, lines = {}, set(), set(), set(), []
    batch, heads, counts, prompts = None, [], {}, {}
    cancelled = False
    for e in events:
        kind, name = e["event"], e.get("name")
        if kind == "add":
            require(name not in last, "duplicate request")
            last[name] = []
            active.add(name)
        elif kind == "plan":
            counts = e["counts"]
        elif kind == "packed":
            batch, heads = e, []
            names, starts = batch["names"], batch["starts"]
            require(set(names) == set(counts) == active, "expected this run's synchronous members")
            require(
                starts[0] == 0 and starts[-1] == len(e["inputs"]) == len(e["pos"]), "segment length"
            )
            require(
                len(starts) == len(names) + 1 and e["take"] == [n - 1 for n in starts[1:]],
                "generation rows",
            )
            require(
                all(counts[r] == starts[i + 1] - starts[i] for i, r in enumerate(names)), "count"
            )
        elif kind == "head":
            heads.append(e["inputs"][0])
        elif kind == "free":
            require(name in active and name not in free, "unexpected cache release")
            free.add(name)
        elif kind == "output":
            require(name in active and name in batch["names"], "output without request")
            prompts.setdefault(name, e["prompt"])
            require(prompts[name] == e["prompt"], "changed prompt")
            i = batch["names"].index(name)
            lo, hi = batch["starts"][i : i + 2]
            expected = e["prompt"] + last[name]
            count = 1 if last[name] else len(e["prompt"])
            require(
                batch["inputs"][lo:hi] == expected[-count:]
                and batch["pos"][lo:hi] == list(range(len(expected) - count, len(expected))),
                f"wrong prefix for {name}",
            )
            require(
                e["ids"][:-1] == last[name] and len(e["ids"]) == len(e["scores"]) and e["ids"],
                "need immutable cumulative snapshots",
            )
            if name == "score" and not last[name]:
                require(
                    heads == [1, 3]
                    and len(e["prompt_scores"]) == 4
                    and e["prompt_scores"][0] is None,
                    "missing prompt readout",
                )
            else:
                require(heads == [len(batch["names"])], "unexpected head size")
            lines.append(
                f"{name}  positions {batch['pos'][lo:hi]}  row {hi-1}  "
                f"new {e['ids'][-1]}  heads {heads}"
            )
            last[name] = e["ids"]
            if e["done"]:
                require(e["done"] == "length" and name in free, "check termination")
                done.add(name)
                active.remove(name)
        elif kind == "cancel":
            require(
                active == {"cancel"} and len(last["cancel"]) == 1, "cancel must follow one output"
            )
            cancelled = True
        elif kind == "return":
            require(cancelled and not e["pending"] and "cancel" in free, "incomplete abort")
            active.remove("cancel")
        elif kind != "engine":
            raise ValueError(kind)
    require(
        not active
        and done == {"A", "B", "C", "after", "first", "warm", "score"}
        and last["first"] == last["warm"] == last["score"] == last["A"][:3]
        and len(last["A"]) == 4
        and len(last["B"]) == 1
        and len(last["C"]) == 2
        and free == set(last)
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
