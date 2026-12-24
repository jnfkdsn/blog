"""Chapters 20–22. Replay the real scheduler, then change just one decision offline."""
from pathlib import Path
import sys

from read import MIB, storage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import Clock, ROOT, data, replay
from engine.scheduler import choose, validate
from policies import Planner, workloads

ROW = 112 * 1024


def active(length, method):
    # storage() takes the prompt length including one pending input, and
    # reserves 32 new slots. This question only charges the existing history.
    return storage(length + 1, method) - 32 * ROW


def decision():
    jobs = dict(workloads("test"))["code"]
    planner = Planner()
    views = []

    def record(*args):
        views.append(args[:-1])
        return planner(*args)

    folder = ROOT / "results/online"
    turns = replay(jobs, "fifo", Clock(folder / "fit.txt").line, planner=record)
    ready, free, budget, width, chunk = views[151]
    assert free == 2 and turns[152]["evict"] == ["11"]
    request = next(r for r in ready if r.name == "11")
    assert (request.done, request.held, request.known) == (160, 10, 161)
    print("line clock, turn 152:", [(r.name, r.done, r.held) for r in ready])
    print("one frame MiB", width*ROW / MIB)
    for name in ("full", "four", "two"):
        size = active(request.done, name)
        saving = request.done*ROW - size
        print(name, "active MiB", size/MIB, "saved MiB", saving/MIB,
              "whole frames if repacked", saving//(width*ROW))

    # The extra frame is a counterfactual in this single proposal only.
    # The scheduler still sees ten logical pages for request 11.
    def propose(order, available):
        args = order, available, budget, width, chunk
        victims, work = choose(*args)
        validate(*args, victims, work)
        print("free", available, "jobs", work, "evict", victims)
        return dict(work)

    assert propose(ready, free) == {n: q for n, _, q in turns[151]["spans"]}
    assert propose(ready, free + 1) == {"7": 1, "10": 48}
    priority = sorted(ready, key=lambda r: r.name == "10")
    assert propose(priority, free) == {"7": 1, "11": 1, "10": 16}
    assert propose(priority, free + 1) == {"7": 1, "11": 1, "10": 32}

    # Check where the loss actually occurred in each device run.
    found = []
    for name, _, trace in data(folder / "test.txt", "test"):
        if name != "code" or trace["policy"] != "fifo":
            continue
        done = 0
        for i, turn in enumerate(trace["turns"], 1):
            if "11" in turn["evict"]:
                found.append((i, done))
                done = 0
            for n, h, q in turn["spans"]:
                if n == "11":
                    assert h == done
                    done += q
    print("GPU runs, (eviction turn, valid rows)", found)
    assert found == [(150, 128)] * 3
    assert active(128, "full") == active(128, "four") == active(128, "two")


if __name__ == "__main__":
    decision()
