"""Shape paths over independent axes. All inputs and outputs on CPU."""
import torch
from observe import Trace, snapshot, save


def select(hidden, take):
    return hidden.index_select(0, take).sum(-1)


def grouped(hidden, take):
    n = hidden.size(0)
    if n % 4 == 0:
        y = hidden.view(n // 4, 4, hidden.shape[1]).sum(-1).flatten()
    else:
        y = hidden.sum(-1)
    return y.index_select(0, take)


def padded(hidden, take):
    n, d = hidden.shape
    tiles = (n+3)//4
    y = torch.nn.functional.pad(hidden, (0, 0, 0, tiles*4-n))
    return y.view(tiles, 4, d).sum(-1).flatten()[:n].index_select(0, take)


def no_view(hidden, take):
    return hidden.sum(-1).index_select(0, take)


def compact(positions):
    return positions[positions >= 0] + 1


def trial(fn, sizes, dynamic):
    torch.compiler.reset()
    events = Trace()
    opt = torch.compile(fn, backend=events.backend, dynamic=dynamic, fullgraph=True)
    out = []
    for n, b in sizes:
        x = torch.arange(n*13, dtype=torch.float32).reshape(n, 13).clone()
        take = torch.arange(n-b, n)
        result, row = events.invoke(opt, x, take)
        assert torch.equal(result, select(x, take))
        out.append(dict(n=n, b=b, **row, values=result.tolist()))
    entries = snapshot(fn, terms=("TENSOR_MATCH", "SYMBOLIC_SHAPE_GUARD", "LAMBDA_GUARD"))
    return dict(name=fn.__name__, dynamic=dynamic, records=out,
                graphs=events.graphs, entries=entries)


def cardinality(enabled):
    torch.compiler.reset()
    t = Trace()
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=enabled):
        opt = torch.compile(compact, backend=t.backend, dynamic=False, fullgraph=True)
        out = []
        for ids in ([3, -1, 0, 8], [-1]*4, [-1, -1, 1, -1]):
            x = torch.tensor(ids)
            try:
                result, row = t.invoke(opt, x)
            except torch._dynamo.exc.Unsupported as e:
                return dict(enabled=enabled, failure=str(e).splitlines()[0])
            assert torch.equal(result, compact(x))
            out.append(dict(ids=ids, values=result.tolist(), **row))
        return dict(enabled=enabled, graphs=t.graphs, records=out)


def budget():
    torch.compiler.reset()
    t = Trace()
    rows = []
    with torch._dynamo.config.patch(recompile_limit=2):
        fn = torch.compile(select, backend=t.backend, dynamic=False, fullgraph=False)
        for n in [4, 6, 8, 4, 8]:
            x = torch.arange(n*13, dtype=torch.float32).reshape(n, 13).clone()
            take = torch.tensor([0, n-1])
            result, record = t.invoke(fn, x, take)
            assert torch.equal(result, select(x, take))
            rows.append(dict(n=n, **record, values=result.tolist()))
    return rows


@torch.no_grad()
def main():
    calls = [(4, 2), (6, 2), (8, 2), (4, 2), (4, 1), (4, 0), (7, 2)]
    cases = {str(d): trial(select, calls, d) for d in [False, None, True]}
    cases["equal"] = trial(select, [(4, 4), (6, 6), (6, 2), (5, 2), (8, 8)], True)
    branch = [(8, 2), (12, 2), (7, 2), (9, 2), (4, 2), (8, 2)]
    cases["grouped"] = trial(grouped, branch, True)
    cases["padded"] = trial(padded, branch, True)
    cases["no_view"] = trial(no_view, branch, True)
    for name, case in cases.items():
        print(name, [r["run"] for r in case["records"]])
    save("shapes", dict(cases=cases, budget=budget(), counts=[cardinality(i) for i in (False, True)]))


if __name__ == "__main__":
    main()
