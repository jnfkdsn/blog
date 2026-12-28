"""A real alignment operation followed by a deliberately small grouped product."""

import os
from pathlib import Path
import sys
import torch
import triton
import triton.language as tl
import vllm
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

sys.path.insert(0, os.environ["XFER"])
import capture_router as router


@triton.jit
def project(X, W, permutation, experts, size, Y):
    tile = tl.program_id(0)
    if 16 * tile >= tl.load(size):
        return
    i = tl.arange(0, 16)
    j = tl.arange(0, 32)
    k = tl.arange(0, 64)
    e = tl.load(experts + tile)
    job = tl.load(permutation + 16 * tile + i)
    valid = job < 32
    # Each logical input has four assignments. Output is per assignment.
    a = tl.load(X + (job[:, None] // 4) * 64 + k[None, :], mask=valid[:, None], other=0.0)
    b = tl.load(W + e * 2048 + k[:, None] * 32 + j[None, :])
    y = tl.dot(a, b)
    tl.store(Y + job[:, None] * 32 + j[None, :], y, mask=valid[:, None])


@torch.no_grad()
def main():
    assert vllm.__version__ == "0.11.2"
    folder = Path(os.environ["M35"])
    w = router.local(folder, "gate.weight").view(32, 2048)
    b = router.local(folder, "expert_bias")
    row = torch.arange(1, 9, dtype=torch.float64)[:, None]
    col = torch.arange(1, 2049, dtype=torch.float64)[None, :]
    x = torch.cos(col * row / 31) + torch.sin(col * (row + 1) / 13)
    x = x / x.square().mean(1, keepdim=True).sqrt()
    s = torch.sigmoid(x @ w.T) + b
    tops = s.topk(5)
    assert (tops.values[:, 3] > tops.values[:, 4]).all()
    routes = tops.indices[:, :4].contiguous()
    plans = {"same": [0] * 8, "different": list(range(8)), "reverse": list(reversed(range(8)))}
    torch.manual_seed(192)
    weights = torch.randn(32, 64, 32, device="cuda", dtype=torch.float16)
    values = x[:, :64].contiguous().to(device="cuda", dtype=torch.float16)
    active = torch.empty_like(values)
    ids = torch.empty(8, 4, dtype=torch.int32, device="cuda")
    y = torch.empty(32, 32, device="cuda", dtype=torch.float32)

    def stage(idx):
        active.copy_(values[idx])
        ids.copy_(routes[idx])

    def body():
        p, e, n = moe_align_block_size(ids, 16, 32)
        project[(e.numel(),)](active, weights, p, e, n, y)
        return p, e, n

    stage(plans["same"])
    for _ in range(3):
        body()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        p, e, n = body()
    checks = {}
    for name, idx in plans.items():
        stage(idx)
        y.fill_(torch.nan)
        g.replay()
        dense = torch.stack(
            [
                a.double() @ weights[expert].double()
                for a, es in zip(active, routes[idx], strict=True)
                for expert in es.tolist()
            ]
        )
        err = (y.double() - dense).abs().max().item()
        assert err < 0.0002
        total = int(n.item())
        blocks = e[: total // 16].tolist()
        tasks = p[:total].tolist()
        assert sorted(j for j in tasks if j != 32) == list(range(32))
        flat = routes[idx].flatten().tolist()
        assert all(j == 32 or blocks[t // 16] == flat[j] for t, j in enumerate(tasks))
        checks[name] = dict(
            ids=routes[idx].tolist(), blocks=blocks, order=tasks, extent=total, max_abs=err
        )
        print(name, total, blocks, err)
    router.save(
        Path(os.environ["RUN_DIR"]) / "router.json",
        dict(
            revision=router.REV,
            torch=str(torch.__version__),
            triton=triton.__version__,
            vllm=vllm.__version__,
            gpu=torch.cuda.get_device_name(),
            size=p.numel(),
            grid=e.numel(),
            cases=checks,
        ),
    )


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    main()
