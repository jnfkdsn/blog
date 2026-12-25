"""Measure KV ownership for the width-limited search, separately from model scoring."""
import json
from pathlib import Path
import sys

from tasks import RESULTS, TEMP
from search import expand
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.pages import Pool


def allocate(width, serial=False, page=4):
    data = json.loads((RESULTS/"tree.json").read_text())
    prompt = tuple(data["prompt"])
    pool = Pool(100, page)
    slots, copies = {}, []
    def clone(src, dst, n):
        copies.append(n)
        for i in range(n):
            slots[dst,i] = slots[src,i]
    def count():
        return len(pool.refs)-len(pool.free())
    def inspect(key):
        t = pool.current(key)
        assert tuple(slots[t.locate(i,page)] for i in range(t.length)) == (
            prompt+tuple(15+int(c) for c in key))

    pool.open("")
    root = pool.reserve("",len(prompt),clone)
    for i, token in enumerate(prompt):
        slots[root.locate(i,page)] = token
    pool.finish("",root)
    live = {"":1.}
    high = count()
    for depth in range(1,4):
        scores = expand(data["scores"], live, TEMP)
        keys = sorted(scores, key=lambda k:(-scores[k],k))[:width]
        for child in keys:
            pool.fork(child[:-1],child)
        for key in live:
            pool.drop(key)
        before = peak = count()
        copies.clear()
        drafts = []
        for child in keys:
            t = pool.reserve(child,1,clone)
            slots[t.locate(t.length-1,page)] = 15+int(child[-1])
            peak = max(peak,count())
            if serial:
                pool.finish(child,t)
            else:
                drafts.append((child,t))
        for child,t in drafts:
            pool.finish(child,t)
        for key in keys:
            inspect(key)
        high = max(high,peak)
        print(keys, "before/peak/after", before,peak,count(), "copied slots",sum(copies))
        live = {k:scores[k] for k in keys}
    # Terminal digit is selected from logits. No fifth digit is requested.
    for key in live:
        pool.drop(key)
    assert count()==0
    return high


if __name__ == "__main__":
    for width in (3,4):
        for serial in (False,True):
            print("width",width,"serial",serial)
            print("peak",allocate(width,serial))
