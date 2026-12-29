"""First-layer projection at two row counts, with one fixed normalized input."""
from pathlib import Path
import argparse
import json

import torch
from safetensors import safe_open


def experiment(model, root):
    info = json.loads((root / "cold/run.json").read_text())
    ids = info["steps"][0]["ids"]
    assert len(ids) == 33
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def weight(name):
        name = "model." + name + ".weight"
        with safe_open(model / index[name], framework="pt") as f:
            return f.get_tensor(name)

    norm = weight("layers.0.input_layernorm").cuda().float()
    emb = weight("embed_tokens")[ids].cuda().float()
    normed = (emb * torch.rsqrt(emb.square().mean(-1, True) + 1e-6) * norm).bfloat16()
    qkv = torch.cat([weight("layers.0.self_attn." + a + "_proj") for a in "qkv"]).cuda()
    assert qkv.shape == (4096, 2048) and qkv.dtype == torch.bfloat16
    x = normed.new_zeros(128, 2048)
    x[:33].copy_(normed)
    ref = x[:33].cpu().double() @ qkv[3072:].cpu().double().T

    def project():
        results, vs = {}, []
        for case, t in (("cold", 64), ("wide", 128)):
            # Same pointers, valid input, stride and weights.
            v = torch.mm(x[:t], qkv.T)[:33, 3072:].cpu()
            vs.append(v)
            p = root / ("layers-" + case) / "v0.bf16"
            actual = torch.from_file(str(p), size=33 * 1024, dtype=v.dtype).view_as(v)
            err = v.double() - ref
            results[t] = dict(disagree_with_engine=int((v != actual).sum()),
                              max_error=err.abs().max().item(),
                              disagree_with_rounded=int((v != ref.bfloat16()).sum()))
        diff = vs[0] != vs[1]
        results["changed"] = int(diff.sum())
        if diff.any():
            delta = (vs[0].float() - vs[1].float()).abs()
            r, j = divmod(int(delta.argmax()), 1024)
            results["one"] = [r, j, ref[r, j].item(), vs[0][r, j].item(), vs[1][r, j].item()]
        return results

    flags = torch.backends.cuda.matmul
    previous = flags.allow_bf16_reduced_precision_reduction
    try:
        result = dict(original=previous, default=project())
        flags.allow_bf16_reduced_precision_reduction = False
        result["restricted"] = project()
    finally:
        flags.allow_bf16_reduced_precision_reduction = previous
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "runs/compile")
    a = p.parse_args()
    report = experiment(a.model, a.root)
    (a.root / "projection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
