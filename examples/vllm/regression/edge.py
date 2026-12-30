"""Repeat the 85/86 boundary in a fresh process with paired, balanced order."""

import argparse
import json
import random
from pathlib import Path

from engine import BASE, active, add, start
from measure import drain


def run(engine, seed, manager):
    import torch

    guard = manager.dispatch
    policies = dict(ag=manager.unguarded_dispatch, guard=guard)
    sizes = {"85": [85], "86": [86], "43+42": [43, 42], "43+43": [43, 43]}

    def issue(tag):
        assert not active(engine)
        if engine.reset_prefix_cache() is not True:
            raise RuntimeError("prefix cache still active")
        for i, width in enumerate(sizes[tag]):
            begin = 400 + i * 1000
            add(engine, str(i), list(range(begin, begin + width)), 1)
        torch.cuda.synchronize()
        r = drain(engine)
        assert set(r["tokens"]) == {str(i) for i in range(len(sizes[tag]))}
        assert all(len(seq) == 1 for seq in r["tokens"].values())
        assert len(set(r["first"].values())) == 1
        return dict(tokens=r["tokens"], ns=r["first"]["0"])

    paths = {}
    rng = random.Random(seed)
    pairs = []
    try:
        # Record actual dispatches separately from timing.
        for tag in sizes:
            paths[tag] = {}
            for key, fn in policies.items():
                calls = []

                def log(*a, **kw):
                    d = fn(*a, **kw)
                    calls.append([d.cg_mode.name, d.num_tokens])
                    return d

                manager.dispatch = log
                issue(tag)
                paths[tag][key] = calls
        orders = {}
        for key in sizes:
            first = ["ag", "guard"] * 12
            rng.shuffle(first)
            orders[key] = first
        for i in range(-3, 24):
            for tag in rng.sample(list(sizes), len(sizes)):
                first = orders[tag][i] if i >= 0 else rng.choice(list(policies))
                order = [first, "guard" if first == "ag" else "ag"]
                row = dict(case=tag, trial=i, order=order)
                for key in order:
                    manager.dispatch = policies[key]
                    row[key] = issue(tag)
                if i >= 0:
                    pairs.append(row)
    finally:
        manager.dispatch = guard
    return dict(seed=seed, paths=paths, pairs=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE / "runs/regression")
    a = p.parse_args()
    base = a.root.resolve()
    out = base / f"edge-{a.seed}"
    out.mkdir(parents=True)
    e, data = start(a.model, "guard", "fixed", base, False, True)
    try:
        manager = e.engine_core.engine_core.model_executor.driver_worker.model_runner.cudagraph_manager
        data.update(run(e, a.seed, manager))
        (out / "run.json").write_text(json.dumps(data, indent=2) + "\n")
    finally:
        e.engine_core.shutdown()
