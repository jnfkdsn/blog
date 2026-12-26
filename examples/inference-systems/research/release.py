"""A two-request service with actual EOS decisions and KV page lifetimes.

Each synchronous tick can serve both requests. There is no preemption. A new
admission needs one page. A and B each fit in one page until their final output.
"""

from math import log
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decoding.sampling import select, draw
from engine.pages import Pool

EOS, FOUR = 0, 1
SCORES = [log(6), log(4)]


def serve(capacity, p, u, hold=False):
    """Same arrival times, uniforms and rubric in both arms. Top-p applies to A."""
    pool = Pool(capacity, 2)
    end = {}
    pages = {}
    answers = {"A": [], "B": []}
    wait = {"A": 0, "B": 1}
    trace = []
    lease = None
    for t in range(3):
        run = []
        for name in list(wait):
            if wait[name] <= t and pool.free():
                pool.open(name)
                del wait[name]
        for name in list(pool.tables):
            n = pool.current(name).length
            draft = pool.reserve(name, 1, None)
            run.append((name, draft, n))
        for name, draft, n in run:
            # One input per row: initial input or previously generated FOUR.
            pool.finish(name, draft)
            if name == "A":
                token = draw(select(SCORES, range(2), 1, 2, p), u) if n == 0 else EOS
            else:
                token = FOUR  # B requested a single digit
            if token != EOS:
                answers[name].append(token)
            pages[name] = draft.length
            if token == EOS or name == "B":
                end[name] = t + 1
                if name == "A" and hold and t == 0:
                    lease, _ = pool.pin(name)
                pool.drop(name)
        trace.append("".join(j[0] for j in run) or "-")
        if t == 1 and lease is not None:
            pool.complete(lease)
    assert len(pool.free()) == capacity and not wait and set(end) == {"A", "B"}
    ok = [int(answers[k] == [FOUR] and end[k] <= 2) for k in ("A", "B")]
    return "".join(map(str, ok)), end["B"] - 1, pages["A"], "/".join(trace)


def main():
    # Weight by the ideal 6:4 law. Both probes avoid the rounded CDF boundary.
    for capacity, hold in [(1, False), (1, True), (2, False)]:
        for p in (1, 0.55):
            scores = [0, 0]
            latency = 0
            for i, count in ((0.3, 6), (0.8, 4)):
                ok, delay, history, trace = serve(capacity, p, i, hold)
                print(
                    "pages",
                    capacity,
                    "hold",
                    hold,
                    "p",
                    p,
                    "mass",
                    count,
                    "/10",
                    "run",
                    trace,
                    "A_KV",
                    history,
                    "B_delay",
                    delay,
                    "hits_AB",
                    ok,
                )
                for k, c in enumerate(ok):
                    scores[k] += count * int(c)
                latency += count * delay
            assert scores[0] == (4 if p == 1 else 0)
            assert scores[1] == (10 if capacity == 2 else 0 if hold else 10 - scores[0])
            print(
                "on-time A B mean",
                scores[0] / 10,
                scores[1] / 10,
                sum(scores) / 20,
                "B_delay",
                latency / 10,
            )


if __name__ == "__main__":
    main()
