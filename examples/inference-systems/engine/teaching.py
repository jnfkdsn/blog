"""Four-row teaching case. The device course uses the same Engine and planner."""

import json
from pathlib import Path

from .iteration import Engine, Request
from .pages import Pool
from .scheduler import completion_order, choose
from checks.sync_pages import inspect


def read(file):
    path = Path(__file__).parents[1] / "cases" / file
    return json.loads(path.read_text())


class Teaching:
    def __init__(self, case, answers, model):
        self.pool = Pool(case["pages"], case["page_size"])
        self.case, self.answers = case, answers
        self.memory = {}
        self.model = None
        if model:
            from .mini import build

            self.model = build()

    def run(self, prefixes, plan, take):
        drafts = {}
        for name, ids in prefixes.items():
            q = len(ids) - self.pool.current(name).length
            drafts[name] = self.pool.reserve(name, q, None)
        past = {}
        for name, ids in prefixes.items():
            # Reconstruct the old prefix from physical slots, checking ownership.
            kv = []
            for i in range(self.pool.tables[name].length):
                slot = drafts[name].locate(i, self.pool.width)
                who, pos, token, v = self.memory[slot]
                if (who, pos, token) != (name, i, ids[i]):
                    raise ValueError("foreign page")
                kv.append(v)
            if self.model is not None and kv:
                import torch

                past[name] = [
                    tuple(
                        torch.cat(slices, dim=2) for slices in zip(*layer, strict=True)
                    )
                    for layer in zip(*kv, strict=True)
                ]
        if self.model is None:
            # The answer tape is private to the backend, unavailable to the policy.
            tokens = {
                r: self.answers[r][
                    len(prefixes[r]) - len(self.case["requests"][r]["prompt"])
                ]
                for r in plan["next"]
            }
            scores = [None] * len(plan["score"])
            error = None
        else:
            import torch
            from .mini import packed, verify

            with torch.no_grad():
                logits, updated = packed(self.model, plan, past)
                inputs = {
                    r: dict(
                        past=self.pool.tables[r].length,
                        input=ids[self.pool.tables[r].length :],
                    )
                    for r, ids in prefixes.items()
                }
                error = verify(
                    self.model,
                    dict(order=list(inputs), requests=inputs),
                    prefixes,
                    logits,
                    updated,
                )
                tokens = {r: int(logits[i].argmax()) for r, i in plan["next"].items()}
                scores = [
                    float(logits[i].log_softmax(-1)[token])
                    for (_, _, i), token in zip(
                        plan["score"], plan["targets"], strict=True
                    )
                ]
        for name, i, token in plan["rows"]:
            slot = drafts[name].locate(i, self.pool.width)
            v = (
                None
                if self.model is None
                else [
                    tuple(x[:, :, i : i + 1].clone() for x in layer)
                    for layer in updated[name]
                ]
            )
            self.memory[slot] = (name, i, token, v)
        for name, t in drafts.items():
            self.pool.finish(name, t)
        return tokens, scores, error


def simulate(capacity=5, policy="evict", arrival=4, model=False, planner=choose):
    case, answers = read("schedule.json"), read("serial.json")
    case["pages"] = capacity
    case["requests"]["C"]["arrival"] = arrival
    backend = Teaching(case, answers, model)
    eng = Engine(backend, case["row_limit"], case["row_limit"], policy, planner)
    pool = eng.pool
    queue = sorted(
        case["requests"].items(), key=lambda item: (item[1]["arrival"], item[0])
    )
    rounds, decisions, scores, errors = [], [], [], []
    now = 0
    while queue or eng.active:
        if not eng.active:
            now = max(now, queue[0][1]["arrival"])
        while queue and queue[0][1]["arrival"] <= now:
            name, r = queue.pop(0)
            if not eng.accept(
                Request(name, r["prompt"], r["limit"], (1,) if name == "B" else ())
            ):
                return dict(status="rejected", name=name, at=now, rounds=rounds)
        view = eng.view(True)
        free = len(pool.free())
        order = completion_order(view, free)
        decisions.append(
            dict(
                at=now,
                free=free,
                need={r.name: r.peak - r.held for r in view},
                order=order,
            )
        )
        event = eng.turn()
        if event is None:
            return dict(status="stalled", at=now, rounds=rounds, decisions=decisions)
        blocks = {n: list(pool.current(n).pages) for n in eng.active}
        rows = []
        for n, h, q in event["spans"]:
            for i in range(h, h + q):
                rows.append(
                    [
                        n,
                        i,
                        eng.active[n].known[i],
                        *pool.current(n).locate(i, pool.width),
                    ]
                )
        end = now + 1 + len(rows)
        scores.extend([[end, *s] for s in event["score"]])
        if model:
            errors.append(event["evidence"])
        exits = [n for n, r in eng.active.items() if len(r.outputs) == r.limit]
        for n in exits:
            eng.drop(n)
        rounds.append(
            dict(
                start=now,
                end=end,
                evict=event["evict"],
                blocks=blocks,
                rows=rows,
                emit=event["emit"],
                exit=exits,
                free=pool.free(),
            )
        )
        now = end
        if len(rounds) > 100:
            raise RuntimeError("repeated preemptions, no completion")
    return dict(
        status="finished",
        rounds=rounds,
        summary=inspect(case, rounds, answers),
        decisions=decisions,
        scores=scores,
        max_error=max(errors, default=None),
    )
