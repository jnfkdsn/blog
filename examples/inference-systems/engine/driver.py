"""Open-loop sender and in-process endpoint. Times in ms on one monotonic clock."""

from collections import defaultdict
from itertools import groupby
from queue import Empty, Queue
from threading import Thread
from time import monotonic_ns, sleep

from .iteration import Engine, Request
from .scheduler import choose


def drive(
    backend,
    cases,
    *,
    budget,
    chunk,
    policy,
    tokenizer=None,
    stream=None,
    stop_ids=(),
    planner=choose,
):
    if not cases or min(budget, chunk) < 1:
        raise ValueError("nonempty workload and positive limits required")
    engine = Engine(backend, budget, chunk, policy, planner)
    pool = engine.pool
    if pool.tables or pool.pending or len(pool.free()) != len(pool.refs):
        raise ValueError("start with an empty pool")
    incoming = Queue()
    arrivals, turns, rejected = [], [], []
    rendered = defaultdict(str)
    start = monotonic_ns()

    def now():
        return (monotonic_ns() - start) / 1e6

    def send():
        order = sorted(cases, key=lambda name: cases[name]["at"])
        for at, ids in groupby(order, key=lambda name: cases[name]["at"]):
            names = list(ids)
            if at > now():
                sleep(max(0, at - now()) / 1000)
            incoming.put((now(), names))

    worker = Thread(target=send, daemon=True)
    worker.start()
    while len(arrivals) < len(cases) or engine.active:
        # The next arrival never depends on the return time of a previous token.
        while len(arrivals) < len(cases):
            try:
                sent, names = incoming.get(block=not engine.active)
            except Empty:
                break
            received = now()
            for name in names:
                job = cases[name]
                r = Request(name, job["ids"], job["limit"], tuple(job.get("score", [])))
                arrivals.append([name, sent, received, len(turns)])
                if not engine.accept(r):
                    rejected.append(name)
        if not engine.active:
            continue
        active = list(engine.active)
        t0 = now()
        event = engine.turn()
        if event is None:
            raise RuntimeError(
                f"stalled before turn {len(turns) + 1}: {engine.view(True)}"
            )
        computed = now()
        # Record allocation at execution, before any exit. Empty tables implicit.
        tables = {
            n: list(pool.current(n).pages) for n in active if pool.current(n).pages
        }
        delivered, exits, cancelled = [], {}, []
        for _, name, ordinal, token in event["emit"]:
            r = engine.active[name]
            reason = (
                "eos"
                if token in stop_ids
                else ("limit" if ordinal == r.limit else None)
            )
            piece = None
            if tokenizer is not None:
                text = tokenizer.decode(
                    r.outputs,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                # Hold an incomplete UTF-8 suffix. This is for this tokenizer only.
                if not reason:
                    text = text.rstrip("\ufffd")
                if not text.startswith(rendered[name]):
                    raise ValueError("a decoder revision rewrote delivered text")
                piece = text[len(rendered[name]) :]
                rendered[name] = text
            if stream is not None:
                stream(name, ordinal, token, piece)
            delivered.append([name, ordinal, now(), piece])
            cancel = cases[name].get("cancel_after")
            if not reason and cancel and ordinal >= cancel and rendered[name]:
                cancelled.append([name, now()])
                reason = "cancel"
            if reason:
                engine.drop(name)
                exits[name] = [reason, now()]
        event.update(
            start=t0,
            computed=computed,
            tables=tables,
            delivered=delivered,
            cancel=cancelled,
            exit=exits,
            free=len(pool.free()),
            end=now(),
        )
        turns.append(event)
    worker.join()
    if len(pool.free()) != len(pool.refs) or pool.tables:
        raise RuntimeError("leaked pages or request")
    return dict(
        budget=budget,
        chunk=chunk,
        policy=policy,
        pages=len(pool.refs),
        width=pool.width,
        arrivals=arrivals,
        rejected=rejected,
        stop_ids=list(stop_ids),
        turns=turns,
    )
