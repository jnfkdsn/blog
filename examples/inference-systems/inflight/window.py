"""Complete batches out of order. Use the same page manager as Engine.turn."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.inflight import Window, preview, MiniPages, Source


def rejected(kind, fn, *args):
    try:
        fn(*args)
    except kind:
        return
    raise AssertionError("expected " + kind.__name__)


def trial(model, cancel):
    import torch
    w = Window(5, 2)
    device = MiniPages(model, w.pool)
    a, b = w.open('A'), w.open('B')
    initial = {a:[2, 5, 7], b:[4, 2]}
    first = w.issue(initial.items())
    routes = preview(first, [b, a])
    print("planned", [(s.owner, s.position, s.producer, s.row) for s in routes])
    assert not w.pool.tables[a].length and len(w.pool.free()) == 2
    rejected(RuntimeError, w.issue, [(a,[1])])
    def run(batch):
        result, scores = device.execute(batch)
        i = 0
        for j in batch.jobs:
            ref, kv = model(torch.tensor([initial[j.owner]]))
            torch.testing.assert_close(scores[i:i+len(j.ids)], ref[0, j.start:], rtol=0, atol=1e-12)
            torch.testing.assert_close(device.history(j.draft, j.draft.length), kv, rtol=0, atol=1e-12)
            i += len(j.ids)
        return result
    def greedy(k):
        return int(model(torch.tensor([initial[k]]))[0][0,-1].argmax())
    def confirm(batch, rows, owners):
        expected = {}
        offset = 0
        for k, start in owners:
            offset += len(initial[k]) - start
            assert rows[offset-1] == greedy(k)
            if not (cancel and k == a):
                expected[Source(k,len(initial[k]),batch.number,offset-1)] = greedy(k)
        accepted = w.retire(batch, rows)
        assert accepted == expected
        print("retired", batch.number, rows, "accepted",
              [(s.owner,s.position,s.row,t) for s,t in accepted.items()], "free", w.pool.free())
        return accepted
    if cancel:
        ok = w.cancel(a)
        again = w.cancel(a)
        assert ok and not again
        print("cancel", a, "free", w.pool.free())
        new = w.open('A')
        initial[new] = [8]
        # First draft would fit. The second request needs two more pages.
        spare = w.open('X')
        rejected(MemoryError, w.issue, [(new, [8]), (spare, [4, 5, 6])])
        assert len(w.pool.free()) == 2 and w.pool.current(new).length == 0
        w.cancel(spare)
        other = w.issue([(new, [8])])
        print("new", new, other.jobs[0].draft.pages, "old", first.jobs[0].draft.pages)
        confirm(other, run(other), [(new,0)])
        assert w.active(new)
    rows = run(first)
    assert w.pool.tables[b].length == 0  # physical writes finished, not yet published
    out = confirm(first, rows, [(a,0),(b,0)])
    rejected(ValueError, w.retire, first, rows)
    items = w.resolve(routes, out)
    expected = [(k,[greedy(k)]) for k in ([b] if cancel else [b,a])]
    assert items == expected
    print("next", items)
    starts = [(k,len(initial[k])) for k,_ in expected]
    for k,t in expected:
        initial[k].extend(t)
    nxt = w.issue(items)
    confirm(nxt, run(nxt), starts)
    rejected(ValueError, w.resolve, routes, out)
    for k in list(w.live.values()):
        w.cancel(k)
    assert len(w.pool.free()) == 5 and not w.pending


if __name__ == '__main__':
    import torch
    from engine.mini import build
    with torch.inference_mode():
        net = build()
        trial(net, False)
        trial(net, True)
