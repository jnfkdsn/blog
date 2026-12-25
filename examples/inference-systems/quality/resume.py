"""Two branches, one simulated reservation, no network. Exercise the engine's real KV slots."""
from pathlib import Path
import sys
import json
import torch
from tasks import RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.pages import Pool
from engine.mini import build
from engine.inflight import Job, Batch, MiniPages
from engine.workflow import Pauses
from checks.numeric import cache_error, error


class Desk:
    """An idealized atomic, deduplicating tool within one process."""
    def __init__(self):
        self.log = {}
        self.actions = 0

    def reserve(self, key, ticket):
        if key not in self.log:
            self.actions += 1
            self.log[key] = (ticket, "accepted")
        saved, result = self.log[key]
        if saved != ticket:
            raise ValueError("different arguments for one operation")
        return result


@torch.inference_mode()
def simulate(wait=8, keep=True, case=1, changed=False, access=True, edit=False, retry=False):
    assert wait > 3
    data = json.loads((RESULTS / "interventions.json").read_text())["tool"]
    raw = data["cases"][case]
    mapping = {}
    def remap(ids):
        return tuple(mapping.setdefault(i,len(mapping)) for i in ids)
    old = remap(data["old"])
    target = remap(raw["desired"])
    if edit:
        target = (31,)+target[1:]  # changed instruction
    assert len(mapping) < 30
    pool = Pool(8, 4)
    model = build()
    store = MiniPages(model, pool)
    control, desk = Pauses("order-17", pool), Desk()
    def append(owner, ids):
        n = pool.current(owner).length
        t = pool.reserve(owner, len(ids)-n, store.copy)
        try:
            _, z = store.execute(Batch(1,(Job(owner,n,tuple(ids[n:]),t),)))
            ref, kv = model(torch.tensor([ids]))
            error(z, ref[0,n:], "entire suffix")
            cache_error(store.history(t,len(ids)), kv)
        except Exception:
            pool.finish(owner, t, abort=True)
            raise
        pool.finish(owner,t)
        return int(z[-1].argmax())
    def used():
        return len(pool.refs)-len(pool.free())

    a, b = ("A",0), ("B",0)
    pool.open(a)
    append(a,old)
    pool.fork(a,b,8)
    other = old[:8]+(30,)*4
    append(b,other)
    assert used()==4
    call = control.pause(a,old,"v1",keep)
    backup = control.pause(b,other,"v1")
    result = desk.reserve(call,17)
    # Three ticks later cancel the backup. Its eventual result must not start work.
    both = used()
    removed = control.cancel(backup)
    assert removed
    alone = used()
    events = [control.receive(backup, "alternate"), control.receive(call, result),
              control.receive(call, desk.reserve(call,17))]
    assert events == ["stale", "ready", "duplicate"]
    assert desk.actions == 1
    for operation in [lambda: desk.reserve(call,19),lambda: control.receive(call,"different")]:
        try:
            operation()
        except ValueError:
            pass
        else:
            raise AssertionError("accepted conflict")
    def serialize(response):
        assert access and response == "accepted"
        return target
    cost = both*3 + (wait-3)*alone
    try:
        r, n, ids = control.resume(call, authorized=access, scope="v2" if changed else "v1",
                                   render=serialize)
    except PermissionError:
        assert not access and not used() and not control.waiting
        return dict(blocked=True, actions=desk.actions, pages_time=cost)
    assert pool.current(r).length == n
    top = append(r,ids)
    # Force a common successor. The full reference is independent of the reused slots.
    probe = append(r,ids+(29,))
    status = control.receive(call,result)
    assert status=="duplicate" and call not in control.waiting
    pool.drop(r)
    if retry:
        # Lose all model state. Replay the recorded result without submitting again.
        saved = serialize(control.receipts[call])
        pool.open(r)
        again = append(r,saved)
        after = append(r,saved+(29,))
        assert again == top and after == probe
        pool.drop(r)
    assert not used() and desk.actions==1 and not control.waiting
    # Probe and optional post-completion audit lie outside the illustrative clock.
    return dict(pages=(both,alone), pages_time=cost, reuse=n, compute=len(ids)-n,
                arrival=wait+len(ids)-n+1, actions=desk.actions, top=top, probe=probe)


def reuse_name():
    # A new waiting branch reuses the display name, never the earlier call ID.
    p = Pool(2, 4)
    c = Pauses("same-order",p)
    def open_wait(g):
        owner = ("B",g)
        p.open(owner)
        t = p.reserve(owner,2,None)
        p.finish(owner,t)
        return c.pause(owner,(1,2),"v1")
    first = open_wait(1)
    c.cancel(first)
    second = open_wait(2)
    late = c.receive(first, "old")
    current = c.receive(second, "new")
    assert (late,current)==("stale","ready") and first not in c.receipts
    owner, n, ids = c.resume(second,authorized=True,scope="v1",render=lambda _:(1,2,3))
    assert n==0
    t = p.reserve(owner,len(ids),None)
    p.finish(owner,t)
    third = c.pause(owner,ids,"v1")
    repeated = c.receive(second,"new")
    assert second.branch == third.branch == "B" and second.serial != third.serial
    assert repeated=="duplicate" and third in c.waiting and third not in c.receipts
    c.cancel(third)
    assert len(p.free())==2
    print("same name",late,current,repeated,"free",len(p.free()))


if __name__ == "__main__":
    reuse_name()
    for opts in ({},dict(keep=False),dict(case=0),dict(wait=14),dict(wait=14,keep=False),
                 dict(changed=True),dict(access=False),dict(edit=True),dict(retry=True)):
        print(opts, simulate(**opts))
