"""One request: keep generating, or stop on the selected identifier 11."""
import argparse
import torch
from observe import Trace, snapshot, save


def choose(scores):
    return scores.argmax(-1)


def step(scores, count):
    token = choose(scores)
    new = count + 1
    if token.item() == 11:
        return token, new, torch.zeros_like(new)
    return token, new, new + 1


def on_tensor(scores, count):
    token = choose(scores)
    new = count + 1
    limit = torch.where(token == 11, torch.zeros_like(new), new + 1)
    return token, new, limit


def stop(new):
    return torch.zeros_like(new)


def more(new):
    return new + 1


def control(scores, count):
    token = choose(scores)
    new = count + 1
    limit = torch.cond(token == 11, stop, more, (new,))
    return token, new, limit


def inputs(device):
    for i, k in enumerate((7, 11, 7)):
        scores = torch.zeros(16, device=device)
        scores[k] = 1
        yield scores, torch.tensor(5+i, device=device)


def trial(f, full, scalar, device):
    torch.compiler.reset()
    events = Trace()
    records = []
    failure = None
    with torch._dynamo.config.patch(capture_scalar_outputs=scalar):
        compiled = torch.compile(f, backend=events.backend, fullgraph=full, dynamic=False)
        for x, count in inputs(device):
            try:
                result, row = events.invoke(compiled, x, count)
            except torch._dynamo.exc.Unsupported as e:
                failure = dict(type=type(e).__name__, message=str(e).splitlines()[0])
                break
            assert all(torch.equal(a, b) for a, b in zip(result, step(x, count), strict=True))
            records.append(dict(**row, outputs=[int(t) for t in result]))
        entries = snapshot(f, bytecode=True)
    return dict(name=f.__name__, full=full, capture_scalar=scalar, records=records,
                failure=failure, graphs=events.graphs, entries=entries)


@torch.no_grad()
def main(device):
    # Control inputs are independent trials. The counters are NOT a serving loop.
    rows = [trial(f, full, scalar, device) for f, full, scalar in (
        (step, False, False), (step, True, False), (step, True, True),
        (step, False, True), (on_tensor, True, False), (control, True, False))]
    for r in rows:
        print(r["name"], r["full"], r["capture_scalar"], len(r["graphs"]),
              [p["run"] for p in r["records"]], r["failure"])
    save("branch-"+device, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    main(parser.parse_args().device)
