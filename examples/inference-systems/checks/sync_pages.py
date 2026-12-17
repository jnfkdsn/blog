"""Independent reader of one *synchronous* paged trace. Standard library only.

The case and optional serial answers are trusted fixtures. The submitted trace
contains no model objects. It may change policy, page numbers and batch order.
"""

import argparse
import json
from itertools import pairwise
from pathlib import Path


def inspect(case, trace, serial=None):
    """Rebuild the request frontiers without the engine's allocator or scheduler."""

    def require(ok, detail):
        if not ok:
            raise ValueError(f"round {step}: {detail}")

    def distinct_names(items, where):
        require(isinstance(items, list) and all(isinstance(x, str) for x in items), where)
        require(len(set(items)) == len(items), f"duplicate in {where}")
        return set(items)

    def integers(items, n=None):
        return (
            isinstance(items, list)
            and (n is None or len(items) == n)
            and all(type(i) is int and i >= 0 for i in items)
        )

    step = 0
    require(case["format"] == "sync-pages-v1", "wrong case format")
    require(isinstance(trace, list), "expected a list of rounds")
    requests = case["requests"]
    width, capacity = case["page_size"], case["pages"]
    pool = set(range(capacity))
    # Known tokens include outputs already committed but possibly never evaluated.
    known = {rid: list(req["prompt"]) for rid, req in requests.items()}
    seen = {rid: [] for rid in requests}
    mapped = {rid: [] for rid in requests}
    computed = dict.fromkeys(requests, 0)
    finished = set()
    if serial is not None:
        require(
            set(serial) == set(requests)
            and all(integers(serial[r], req["limit"]) for r, req in requests.items()),
            "serial answers",
        )
    now = work = pairs = 0
    for step, event in enumerate(trace, 1):
        require(
            isinstance(event, dict)
            and set(event) == {"start", "end", "evict", "blocks", "rows", "emit", "exit", "free"},
            "fields",
        )
        active = set(requests) - finished
        require(active, "extra round")
        now = max(now, min(requests[r]["arrival"] for r in active))
        ready = {r for r in active if requests[r]["arrival"] <= now}
        rows, blocks = event["rows"], event["blocks"]
        require(isinstance(rows, list) and 0 < len(rows) <= case["row_limit"], "row budget")
        require(
            integers([event["start"], event["end"]])
            and (event["start"], event["end"]) == (now, now + 1 + len(rows)),
            "clock",
        )
        require(isinstance(blocks, dict) and set(blocks) == ready, "arrivals or exits")
        evicted = distinct_names(event["evict"], "evict")
        require(evicted <= ready and all(mapped[r] for r in evicted), "invalid eviction")
        for r in evicted:
            mapped[r], computed[r] = [], 0

        # A partial page is exclusive. Retained logical pages cannot silently move.
        occupied = set()
        for r in sorted(ready):
            pages = blocks[r]
            require(integers(pages) and set(pages) <= pool, f"{r} page number")
            require(
                len(set(pages)) == len(pages) and not occupied.intersection(pages), "page collision"
            )
            require(pages[: len(mapped[r])] == mapped[r], f"{r} lost retained page")
            mapped[r] = pages
            occupied.update(pages)

        last = {}
        for i, row in enumerate(rows):
            require(
                isinstance(row, list)
                and len(row) == 5
                and isinstance(row[0], str)
                and integers(row[1:]),
                f"row {i} format",
            )
            r, pos, token, page, offset = row
            require(r in ready - evicted, f"row {i} unavailable")
            require(r not in last or last[r] == i - 1, f"row {i} split segment")
            require(computed[r] == pos < len(known[r]) and known[r][pos] == token, f"row {i} input")
            block, slot = divmod(pos, width)
            require(
                block < len(mapped[r]) and (mapped[r][block], slot) == (page, offset),
                f"row {i} slot",
            )
            last[r] = i
            computed[r] += 1
            pairs += pos + 1
        for r in ready:
            require(len(mapped[r]) == (computed[r] + width - 1) // width, f"{r} page count")

        # Only an input at the known frontier can choose the next token.
        want = {r for r in last if computed[r] == len(known[r])}
        require(isinstance(event["emit"], list), "emit format")
        exits = set()
        for item in event["emit"]:
            require(
                isinstance(item, list)
                and len(item) == 4
                and isinstance(item[1], str)
                and integers([item[0], item[2], item[3]]),
                "emit fields",
            )
            row, r, ordinal, token = item
            require(r in want and row == last[r], f"{r} source row")
            require(ordinal == len(seen[r]) + 1, f"{r} ordinal")
            if serial is not None:
                require(token == serial[r][ordinal - 1], f"{r} serial token")
            known[r].append(token)
            seen[r].append(event["end"])
            want.remove(r)
            if ordinal == requests[r]["limit"]:
                exits.add(r)
        require(not want, "missing output")
        require(distinct_names(event["exit"], "exit") == exits, "wrong exit")
        finished.update(exits)
        for r in exits:
            occupied.difference_update(mapped[r])
            mapped[r], computed[r] = [], 0
        free = event["free"]
        require(integers(free) and sorted(free) == sorted(pool - occupied), "pool after exit")
        work += len(rows)
        now = event["end"]

    require(finished == set(requests), "unfinished request")
    return dict(
        rows=work,
        visible_pairs_per_head=pairs,
        end=now,
        emitted=seen,
        ttft={r: t[0] - requests[r]["arrival"] for r, t in seen.items()},
        flow=sum(t[-1] - requests[r]["arrival"] for r, t in seen.items()),
        max_gap=max((b - a for t in seen.values() for a, b in pairwise(t)), default=None),
        serial_checked=serial is not None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--serial", type=Path, help="optional independently generated token lists")
    args = parser.parse_args()
    try:
        result = inspect(
            json.loads(args.case.read_text()),
            json.loads(args.trace.read_text()),
            json.loads(args.serial.read_text()) if args.serial else None,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))
