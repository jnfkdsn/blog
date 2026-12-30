"""Single layer H2D control. No tokenizer, no vLLM weight loader, no page eviction."""

from shared import BASE, save
import argparse, time
from pathlib import Path
import torch
from safetensors import safe_open


def run(src, root):
    with safe_open(src / "model.safetensors", framework="pt") as f:
        assert torch.equal(
            f.get_tensor("lm_head.weight"), f.get_tensor("model.embed_tokens.weight")
        )
        ref = torch.cat(
            [
                f.get_tensor("model.layers.0.self_attn." + x + "_proj.weight")
                for x in "qkv"
            ]
        )
        count = len(f.keys())
    with safe_open(
        root / "grouped/model-00001-of-00002.safetensors", framework="pt"
    ) as f:
        grouped = f.get_tensor("model.layers.0.self_attn.by_group.weight")
        parts = [x.reshape(-1, 1024) for x in grouped.split([2, 1, 1], 1)]
        device = torch.empty_like(ref, device="cuda")

        def measure(xs):
            sinks = device.split([x.shape[0] for x in xs])
            ms = []
            for _ in range(12):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for y, x in zip(sinks, xs):
                    y.copy_(x)
                torch.cuda.synchronize()
                ms.append(1e3 * (time.perf_counter() - start))
            assert torch.equal(device.cpu(), ref)
            return ms[3:]

        save(
            root,
            "transfer",
            keys=count,
            equal=True,
            bytes=ref.nbytes,
            strides=[list(t.stride()) for t in parts],
            one_ms=measure([ref]),
            three_ms=measure(parts),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    run(a.model, a.root)
