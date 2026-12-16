"""A synchronous engine with prescribed turns. All times are invented, in ms."""

from dataclasses import dataclass, field

import torch

from checks.contract import checked
from .mini import build, packed, select, verify


@dataclass
class Request:
    prompt: list
    arrival: int
    limit: int
    score: list
    first_draw: float | None = None
    computed: int = 0
    outputs: list = field(default_factory=list)
    sent: int = 0
    closed: str = ""

    @property
    def known(self):
        return self.prompt + self.outputs

    def segment(self):
        return dict(
            past=self.computed,
            input=self.known[self.computed :],
            score=[t for t in self.score if self.computed <= t - 1],
            next=True,
        )


@torch.no_grad()
def run(case, planner, mode):
    """Run forward again after a cancellation. Do not filter a completed trace."""
    req = {n: Request(**cfg) for n, cfg in case["requests"].items()}
    model, cache, events, turns = build(), {}, [], []
    delay = case["delivery_delay"]
    for slot in case["rounds"]:
        start, end = slot["start"], slot["end"]
        names = [n for n in slot["order"] if not req[n].closed]
        if not names:
            continue
        if any(req[n].arrival > start for n in names):
            raise ValueError("scheduled before arrival")
        batch = dict(order=names, requests={n: req[n].segment() for n in names})
        plan = checked(planner, batch)
        turns.append(dict(start=start, end=end, plan=plan))
        # An in-flight call may still read the old cache. Finish it before release.
        cancel = case["cancel"]
        if mode == "cancel" and start < cancel["time"] <= end:
            victim = cancel["name"]
            if victim not in names or req[victim].sent == 0:
                raise ValueError("this example cancels after the first delivery")
            req[victim].closed = "cancel"
            events.append(
                [cancel["time"], victim, "cancel", req[victim].outputs[req[victim].sent :]]
            )
        logits, updated = packed(model, plan, cache)
        verify(model, batch, {n: req[n].known for n in names}, logits, updated)
        for n, t, i in plan["score"]:
            if not req[n].closed:
                events.append(
                    [end, n, "score", t, float(logits[i].log_softmax(-1)[req[n].prompt[t]])]
                )
        for n in names:
            r = req[n]
            if r.closed == "cancel":
                events.append([end, n, "discard", plan["next"][n]])
            else:
                r.computed = len(r.known)
                draw = r.first_draw if not r.outputs else None
                token = select(logits[plan["next"][n]], draw)
                r.outputs.append(token)
                events.append([end, n, "commit", len(r.outputs), token, r.computed])
                if len(r.outputs) == r.limit:
                    r.closed = "length"
                # In merge/cancel, keep item 2 until item 3 or termination.
                if mode == "single" or len(r.outputs) != 2 or r.closed:
                    chunk = r.outputs[r.sent :]
                    events.append([end, n, "send", r.sent + 1, chunk])
                    events.append([end + delay, n, "receive", r.sent + 1, chunk])
                    r.sent = len(r.outputs)
            if r.closed:
                cache.pop(n, None)
                events.append([end, n, "release", r.closed])
            else:
                cache[n] = updated[n]
        del updated
    if cache or any(not r.closed for r in req.values()):
        raise ValueError("schedule ended with live requests")
    return dict(mode=mode, turns=turns, events=sorted(events, key=lambda e: e[0]))
