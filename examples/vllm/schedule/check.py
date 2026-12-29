"""Cross-check the supplied synchronous, one-group traces with the standard library."""

from collections import Counter
import json
import math


def check_pool(config, snapshot):
    pool = snapshot["pool"]
    refs = Counter(
        str(page) for req in snapshot["active"].values() for page in req["pages"]
    )
    assert refs == pool["refs"]
    allowed = set(range(config["capacity"])) - {config["null"]}
    free = pool["free"]
    assert len(set(free)) == len(free)
    assert set(free) == allowed - set(map(int, refs))
    assert set(map(int, refs)) <= allowed and set(map(int, pool["keys"])) <= allowed


def allocation(config, a):
    """Count new pages and returned hits separately, before changing any refs."""
    b = config["block"]
    q = a["prior"]
    old, hits = q["pages"], a["hit"]
    free = a["before"]["free"]
    take_back = set(hits).intersection(free)
    have = len(old) + len(hits)
    start = q["p"] + len(hits) * b
    need = math.ceil((start + a["rows"]) / b) - have
    assert need >= 0
    full = math.ceil(q["n"] / b) - have
    m = config["watermark"] if a["other"] and q["status"] != "RUNNING" else 0
    available = len(free) - len(take_back) - m
    fits = need + a["reserved"] <= available and (not a["full"] or full <= available)
    assert fits == (a["given"] is not None), a
    if fits:
        rest = [page for page in free if page not in hits]
        assert a["given"] == rest[:need]
        assert a["after"]["free"] == rest[need:]
    else:
        assert a["after"] == a["before"]
    if fits:
        refs = Counter(a["before"]["refs"])
        refs.update(str(page) for page in hits + a["given"])
        assert refs == a["after"]["refs"]
    return len(take_back), need, full, m


def rows(config, d, batch, known, tables):
    """Rebuild device inputs and write slots from messages, not the recorded slots."""
    counts = d["counts"]
    assert sum(counts.values()) <= config["budget"]
    assert set(counts) == set(d["new"]) | set(d["delta"])
    assert not d["new"].keys() & d["delta"].keys()
    assert set(counts) == set(batch["uids"]) and len(counts) == len(batch["uids"])
    for uid in d["finished"] + d["preempted"]:
        tables.pop(uid, None)
    b = config["block"]
    offsets = [0]
    for i, uid in enumerate(batch["uids"]):
        if uid in d["new"]:
            msg = d["new"][uid]
            assert uid not in tables and msg["known"] == known[uid]
            tables[uid] = msg["pages"].copy()
        else:
            msg = d["delta"][uid]
            tables[uid].extend(msg["pages"])
        table = tables[uid]
        active = d["active"][uid]
        assert table == active["pages"] == batch["tables"][i]
        start = msg["start"]
        end = start + counts[uid]
        assert 0 <= start < end <= len(known[uid]) == active["n"]
        assert (end, counts[uid]) == (active["p"], active["flight"])
        left = offsets[-1]
        offsets.append(left + counts[uid])
        part = slice(left, offsets[-1])
        assert batch["ids"][part] == known[uid][start:end]
        assert batch["pos"][part] == list(range(start, end))
        slots = [table[p // b] * b + p % b for p in range(start, end)]
        assert slots == batch["slots"][part]
    assert batch["offsets"] == offsets
    assert batch["take"] == [end - 1 for end in offsets[1:]]
    assert all(len(batch[field]) == offsets[-1] for field in ("ids", "pos", "slots"))
    assert len(set(batch["slots"])) == offsets[-1]


def check(events):
    """Checks are for these plain single-GPU cases, without speculative or async work."""
    assert events[0]["event"] == "init" and events[-1]["event"] == "end"
    config = events[0]
    b = config["block"]
    known, tables, by_name, prompts = {}, {}, {}, {}
    scores, done = {}, set()
    # Fixed model, one full-attention group, no adapters or non-text inputs.
    # A small independent oracle can afford to compare the entire prefix.
    key_of, cached, first_hit = {}, {}, {}

    def prefix(uid, stop):
        return prompts[uid]["salt"], tuple(known[uid][:stop])

    def expected_pages(uid, probe):
        cap = prompts[uid]["cap"]
        if not config["args"]["enable_prefix_caching"] or cap == 0:
            return []
        limit = len(known[uid]) - 1
        if not probe and cap is not None:
            limit = min(limit, cap)
        pages = []
        for stop in range(b, limit + 1, b):
            label = key_of.get(prefix(uid, stop))
            # A duplicate key keeps the oldest surviving registration.
            page = next((int(k) for k, v in cached.items() if v == label), None)
            if page is None:
                break
            pages.append(page)
        return pages

    error = 0.0
    turn = 0
    phase = "idle"
    for x in events:
        event = x["event"]
        if event == "before":
            turn += 1
        assert turn == x["t"]
        if event == "add":
            assert (
                phase == "idle" and x["uid"] not in known and x["name"] not in by_name
            )
            uid = x["uid"]
            known[uid] = x["ids"].copy()
            by_name[x["name"]] = uid
            prompts[uid] = x
            scores[uid] = {}
        elif event == "before":
            assert phase == "idle"
            phase = "planning"
            before = x["active"]
            hits, start_at, allocated = {}, {}, {}
        elif event in ("probe", "lookup"):
            uid = x["uid"]
            assert phase == "planning" and x["cap"] == prompts[uid]["cap"]
            pages = expected_pages(uid, event == "probe")
            if event == "probe":
                assert x["estimate"] == len(pages) * b
            else:
                assert x["n"] == len(known[uid])
                assert x["pages"] == pages and x["hit"] == len(pages) * b
                hits[uid] = pages
        elif event == "evict":
            assert phase == "planning" and x["removed"]
            assert cached.pop(str(x["page"])) == x["old"]
        elif event == "allocate":
            assert phase == "planning"
            uid = x["uid"]
            assert x["hit"] == hits.get(uid, [])
            assert x["prior"] == before[uid]
            allocation(config, x)
            if x["given"] is not None:
                start_at[uid] = x["prior"]["p"] + len(x["hit"]) * b
                allocated[uid] = x["rows"]
                first_hit.setdefault(uid, len(x["hit"]) * b)
                # Full pages may be found by a later request in this same batch.
                if config["args"]["enable_prefix_caching"]:
                    table = x["prior"]["pages"] + x["hit"] + x["given"]
                    full = (start_at[uid] + x["rows"]) // b
                    for j, page in enumerate(table[:full], 1):
                        label = x["after"]["keys"][str(page)]
                        assert key_of.setdefault(prefix(uid, j * b), label) == label
                        assert cached.setdefault(str(page), label) == label
                assert len(set(key_of.values())) == len(key_of)
                assert cached == x["after"]["keys"]
        elif event == "decision":
            assert phase == "planning" and allocated == x["counts"]
            phase = "sent"
            decision = x
            check_pool(config, x)
            for uid, msg in (x["new"] | x["delta"]).items():
                assert msg["start"] == start_at[uid]
            assert cached == x["pool"]["keys"]
            for uid in x["preempted"]:
                r = x["active"][uid]
                assert r["status"] == "PREEMPTED" and r["p"] == 0 and not r["pages"]
        elif event == "inputs":
            assert phase == "sent"
            phase = "forward"
            rows(config, decision, x, known, tables)
            batch = x
        elif event == "sample_logits":
            assert phase == "forward" and x["rows"] == len(batch["take"])
            phase = "sampled"
        elif event == "prompt_logits":
            uid = x["uid"]
            assert phase == "sampled" and batch["uids"] == [uid]
            # In these cases one prompt projection fits in a single internal chunk.
            assert x["rows"] == len(batch["ids"])
            targets = [p + 1 for p in batch["pos"] if p + 1 < len(prompts[uid]["ids"])]
            assert targets == [j for j, _, _ in x["check"]]
            for j, tid, value in x["check"]:
                assert tid == prompts[uid]["ids"][j] and j not in scores[uid]
                scores[uid][j] = value
        elif event == "settled":
            assert phase == "sampled"
            check_pool(config, x)
            assert all(r["flight"] == 0 for r in x["active"].values())
            assert cached == x["pool"]["keys"]
            settled = x["active"]
            phase = "confirmed"
        elif event == "deliver":
            assert phase == "confirmed"
            due = {
                uid
                for uid in decision["counts"]
                if decision["active"][uid]["p"] == len(known[uid])
            }
            for item in x["items"]:
                uid = by_name[item["name"]]
                due.remove(uid)
                assert item["cached"] == first_hit[uid]
                p = prompts[uid]
                size = len(p["ids"])
                assert len(item["ids"]) == len(known[uid]) - size + 1
                assert item["ids"][:-1] == known[uid][size:]
                known[uid].append(item["ids"][-1])
                assert (
                    item["done"]
                    == (len(item["ids"]) == p["count"])
                    == (uid not in settled)
                )
                if item["done"]:
                    done.add(uid)
                opts = p["options"]
                if "prompt_logprobs" in opts:
                    targets = range(opts.get("prompt_logprob_start", 0) + 1, size)
                    assert [j for j, _, _ in item["scores"]] == list(targets)
                    for j, tid, value in item["scores"]:
                        assert tid == p["ids"][j]
                        delta = abs(value - scores[uid][j])
                        assert delta < 1e-4, (uid, j, delta)
                        error = max(error, delta)
                else:
                    assert not item["scores"]
            assert not due
            for uid, r in settled.items():
                assert r["n"] == len(known[uid])
            phase = "idle"
        elif event == "end":
            assert phase == "idle" and not x["active"] and done == set(known)
            check_pool(config, x)
    return error


def read(root, tag):
    with (root / (tag + ".txt")).open(encoding="utf-8") as fp:
        events = [json.loads(line) for line in fp]
    if events[0]["mode"] != tag:
        raise ValueError("file name and trace label differ")
    if not __debug__:
        raise RuntimeError("Run Python without -O to check the traces")
    return events, check(events)
