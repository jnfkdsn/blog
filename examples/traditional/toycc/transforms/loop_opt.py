"""Chapter 16. Natural loops with an existing dedicated preheader."""
from toycc.analysis.dataflow import cfg, definition, uses
from toycc.transforms.scalar import total


def loops(graph, dom):
    blocks, pred, succ = cfg(graph)
    for h in blocks:
        tails = [b for b in pred[h] if h in dom[b]]
        if not tails:
            continue
        body = {h}
        while tails:
            b = tails.pop()
            if b not in body:
                body.add(b)
                tails.extend(pred[b])
        outside = [p for p in pred[h] if p not in body]
        if len(outside) == 1 and succ[outside[0]] == (h,):
            yield h, body, outside[0]


def licm(ir, dom):
    """Move total, invariant scalar instructions, producers before consumers."""
    regions = sorted(loops(ir.graph, dom), key=lambda t: len(t[1]))
    for _, body, pre in regions:
        inside = {v for b in body for v in ir.phis[b]}
        inside.update(v for b in body for i in ir.graph[b] if (v := definition(i)) is not None)
        changed = True
        while changed:
            changed = False
            for b, code in ir.graph.items():
                if b not in body:
                    continue
                kept = []
                for inst in code:
                    if inst[0] != "load" and total(inst) and not uses(inst) & inside:
                        ir.graph[pre].insert(-1, inst)
                        inside.remove(definition(inst))
                        changed = True
                    else:
                        kept.append(inst)
                ir.graph[b] = kept
