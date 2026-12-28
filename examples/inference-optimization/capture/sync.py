"""Collect already-warm calls on CUDA. No .item or output check in an NVTX range except in step."""
import torch
from branch import step, on_tensor, control, inputs
from observe import Trace, save


def gap(scores, count):
    token = scores.argmax(-1)
    new = count + 1
    torch._dynamo.graph_break()
    limit = torch.where(token == 11, torch.zeros_like(new), new + 1)
    return token, new, limit


@torch.no_grad()
def main():
    rows = list(inputs("cuda"))[:2]
    ref = [step(*args) for args in rows]
    runs = []
    for f in [step, gap, on_tensor, control]:
        t = Trace()
        opt = torch.compile(f, backend=t.backend, fullgraph=f in (on_tensor, control), dynamic=False)
        for args in rows:
            opt(*args)
        runs.append((f.__name__, t, opt))
    torch.cuda.synchronize()
    seen = []
    torch.cuda.cudart().cudaProfilerStart()
    for name, t, opt in runs:
        for i, args in enumerate(rows):
            tag = name + str(i)
            with torch.cuda.nvtx.range(tag):
                y, rec = t.invoke(opt, *args)
            seen.append((tag, i, y, rec))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    records = {}
    for tag, i, y, row in seen:
        assert not row["new"] and row["run"]
        assert all(torch.equal(a, b) for a, b in zip(y, ref[i], strict=True))
        records[tag] = {**row, "returned": [int(v) for v in y]}
    save("warm", dict(gpu=torch.cuda.get_device_name(), records=records,
                      graphs={name: tap.graphs for name, tap, _ in runs}))


if __name__ == "__main__":
    # Control scalar capture explicitly for the two Python variants.
    with torch._dynamo.config.patch(capture_scalar_outputs=False):
        main()
