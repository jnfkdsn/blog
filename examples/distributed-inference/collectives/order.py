"""Three request plans, then a separate liveness experiment in fresh workers."""

from datetime import timedelta
import time

import torch
import torch.distributed as dist

PLANS = [["A:32", "B:6"], ["B:7", "C:0"], ["B:8", "C:1"]]
SLOTS = [{"A": 2, "B": 4, "C": 9}, {"A": 3, "B": 8, "C": 0}]


def unit(key):
    return 100 * (ord(key[0]) - 64) + int(key[2:])


def rows(rank):
    records = []
    for i, plan in enumerate(PLANS):
        slot = SLOTS[rank]
        local = sorted(plan, key=lambda k: slot[k[0]]) if i == 1 else plan[:]
        # Only round 1 uses a fresh local ordering. The next plan restores
        # agreement; it does not undo earlier model writes in a real engine.
        for mode, order in [("local", local), ("correct", plan), ("both", plan[::-1])]:
            values = torch.tensor([unit(k) * 10**rank for k in order])
            part = values.tolist()
            dist.all_reduce(values)
            restored = values[[order.index(k) for k in plan]].tolist()
            expected = [11 * unit(k) for k in plan]
            assert (restored != expected) == (mode == "local" and i == 1)
            records.append(
                dict(
                    step=i,
                    group_seq=len(records),
                    mode=mode,
                    plan=plan,
                    rows=order,
                    slots=[slot[k[0]] for k in order],
                    part=part,
                    reduced=values.tolist(),
                    restored=restored,
                    expected=expected,
                )
            )
    return records


def groups(rank, case, emit):
    # Every rank constructs the same two distinct groups in the same order.
    groups = {
        k: dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=4))
        for k in "AB"
    }
    order = "BA" if case == "cycle" and rank == 1 else "AB"
    emit("plan", groups=order)
    dist.barrier()  # outside the experiment, in the default group
    if rank == 1 and case == "leave":
        emit("leaving")
        return "left"
    if rank == 1 and case == "slow":
        emit("delay", ms=350)
        time.sleep(0.35)
    for i, name in enumerate(order):
        x = torch.tensor([rank + (1 if name == "A" else 10)])
        emit("enter", local=i, group=name, group_seq=0, op="SUM", input=x.item())
        try:
            dist.all_reduce(x, group=groups[name])
        except RuntimeError as e:
            if case not in ("cycle", "leave"):
                raise
            emit("backend_error", group=name, detail=str(e))
            return "error"  # abandon all groups, exit process
        emit("done", group=name, output=x.item())
        assert x.item() == (3 if name == "A" else 21)
    return "complete"
