"""Project history lengths into a visibility mask. CPU, no weights."""
import json
from pathlib import Path
import torch
from observe import Trace, save, snapshot


def counts(lengths, columns):
    return (columns[None, :] < lengths[:, None]).sum(1)


def measure(frames, dynamic):
    torch.compiler.reset()
    t = Trace()
    fn = torch.compile(counts, backend=t.backend, dynamic=dynamic, fullgraph=True)
    out = []
    for lengths, width in frames:
        x = torch.tensor(lengths)
        cols = torch.arange(width)
        y, event = t.invoke(fn, x, cols)
        assert torch.equal(y, x.clamp(max=width))
        out.append(dict(lengths=lengths, width=width, seen=y.tolist(),
                        legal=max(lengths) <= width, **event))
    guards = snapshot(counts, terms=("TENSOR_MATCH", "SYMBOLIC_SHAPE_GUARD", "LAMBDA_GUARD"))
    return dict(dynamic=dynamic, graphs=t.graphs, records=out, entries=guards)


@torch.no_grad()
def main():
    source = Path(__file__).resolve().parents[1]/"results/model.json"
    turns = json.loads(source.read_text())["schedule"]["turns"]
    ab, ca = [[v+1 for v in row["pos"]] for row in turns]
    # Hypothetical continuation: three additional known rows for C, one for A.
    more = [4, 5, 6, 18]
    # The third case deliberately omits the application-level capacity check.
    frames = [(ab, 17), (ca, 17), (more, 17), (more, 18), (more, 32)]
    result = [measure(frames, d) for d in (False, True)]
    for item in result:
        print(item["dynamic"], [(r["run"], sum(r["seen"]), r["legal"]) for r in item["records"]])
    save("width", result)


if __name__ == "__main__":
    main()
