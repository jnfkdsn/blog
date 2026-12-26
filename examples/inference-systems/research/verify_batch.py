"""Run the feasible allocations on a real CPU model. Forced drafts test state only."""

import torch
from joint import HISTORY, RATES, choose, reserve
from engine.inflight import Batch, Job, MiniPages
from engine.mini import build
from engine.pages import Pool
from engine.speculative import verify
from checks.numeric import cache_error, error


@torch.inference_mode()
def run(capacity):
    model = build()
    pool = Pool(capacity, 2)
    pages = MiniPages(model, pool)
    inputs = {"B": (2, 5, 7), "A": (3, 6, 1, 8)}
    initial = []
    for key, prompt in inputs.items():
        assert len(prompt) == HISTORY[key] + 1
        pool.open(key)
        initial.append(Job(key, 0, prompt[:-1], pool.reserve(key, len(prompt) - 1, None)))
    pages.execute(Batch(0, tuple(initial)))
    for j in initial:
        pool.finish(j.owner, j.draft)

    plan = choose(RATES, HISTORY.values(), 2, 5, len(pool.free()))
    staged = reserve(pool, plan, pages.copy)
    print("pool", capacity, "plan", plan, "free during verification", len(pool.free()))
    jobs = []
    for (branch, t), r in zip(staged.items(), plan, strict=True):
        key = branch[0]
        prompt = inputs[key]
        ids = [prompt[-1]]
        # Construct B with one correct proposal. A fails immediately.
        for i in range(r - 1):
            z, _ = model(torch.tensor([list(prompt) + ids[1:]]))
            top = int(z[0, -1].argmax())
            ids.append(top if key == "B" and i == 0 else (top + 1) % z.size(-1))
        jobs.append(Job(branch, HISTORY[key], tuple(ids), t))
    _, rows = pages.execute(Batch(1, tuple(jobs)))
    assert len(rows) == sum(plan)
    for job, scores in zip(jobs, rows.split(plan), strict=True):
        key = job.owner[0]
        prompt = inputs[key]
        gold, _ = model(torch.tensor([prompt + job.ids[1:]]))
        error(scores, gold[0, job.start :], "all target rows")
        _, old = model(torch.tensor([prompt[:-1]]))
        cache_error(pages.history(pool.current(key), job.start), old)
        result = verify(job.ids[1:], scores.argmax(-1).tolist(), limit=4)
        assert result.accepted == int(key == "B")
        assert result.reason == ("bonus" if key == "B" and len(job.ids) == 2 else "replace")
        # Greedy decoding from the prompt only, independent of the verifier's output.
        expected = ()
        for _ in range(1 + int(key == "B")):
            z, _ = model(torch.tensor([prompt + expected]))
            expected += (int(z[0, -1].argmax()),)
        assert result.tokens == expected and result.pending == expected[-1]
        pool.finish(job.owner, job.draft)
        pool.drop(key)
        pool.fork(job.owner, key, job.start + result.keep)
        pool.drop(job.owner)
        t = pool.current(key)
        history = pages.history(t, t.length)
        tokens = prompt + expected
        assert len(tokens) == t.length + 1
        _, kv = model(torch.tensor([tokens[:-1]]))
        cache_error(history, kv)
        gold, _ = model(torch.tensor([tokens]))
        continuation, _ = model(torch.tensor([[result.pending]]), history)
        error(continuation[0, -1], gold[0, -1], "successor")
        print(
            key,
            "inputs",
            job.ids,
            "accepted",
            result.accepted,
            result.reason,
            "output",
            result.tokens,
            "KV length",
            t.length,
            "next",
            int(continuation[0, -1].argmax()),
        )
    print("free after commit", len(pool.free()))
    for key in HISTORY:
        pool.drop(key)
    assert len(pool.free()) == capacity


if __name__ == "__main__":
    for capacity in (6, 7):
        run(capacity)
