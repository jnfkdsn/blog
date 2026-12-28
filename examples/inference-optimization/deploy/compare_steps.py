"""Compare by logical row and position across two independent vLLM processes."""

from trace_engine import torch, compare, Path, save, json
import sys


def read(p, name):
    return torch.load(p / (name + ".pt"), weights_only=True, map_location="cpu")


if __name__ == "__main__":
    replay, eager = map(Path, sys.argv[1:])
    graphs = json.loads((replay / "steps.json").read_text())["replay"]
    reference = json.loads((eager / "eager.json").read_text())["eager"]
    for a, b in zip(graphs, reference, strict=True):
        for key in ("order", "scheduled", "ids", "positions", "take", "starts", "lengths"):
            assert a[key] == b[key]
        assert a["answer"][a["order"][0]][0] == b["answer"][b["order"][0]][0]
    run = read(replay, "replay")
    base = read(eager, "eager")
    rows = compare(run, base)
    for d, a, b, r in zip(rows, run, base, graphs, strict=True):
        d["by_request"] = {}
        start = 0
        for i, (name, length) in enumerate(zip(r["order"], r["lengths"], strict=True)):
            end = start + length
            changed = a["kv"][:, :, start:end] != b["kv"][:, :, start:end]
            d["by_request"][name] = dict(
                positions=length,
                kv_changed=int(changed.sum()),
                per_layer=changed.flatten(1).sum(1).tolist(),
                tv=d["tv"][i],
            )
            start = end
        assert start == a["kv"].size(2) == b["kv"].size(2)
    save("vs_eager", rows)
