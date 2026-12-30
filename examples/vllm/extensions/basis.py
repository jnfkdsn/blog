"""Recover the first QKV projection row by row. Reuses the pack4 checkpoint."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from shared import BASE, delta, hook, options, runner, save, tensors
from lowbit import AutoAWQConfig, AutoAWQLinearMethod, AutoAWQMarlinLinearMethod, decode
from vllm import LLM
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.quantization.auto_awq import _partition_group_size


def source(path):
    weights = []
    with safe_open(path / "model.safetensors", framework="pt") as f:
        for part in "qkv":
            name = "model.layers.0.self_attn." + part + "_proj."
            weights.append(
                decode(
                    *[f.get_tensor(name + k) for k in ("qweight", "qzeros", "scales")]
                )
            )
        stem = "model.layers.0.mlp.down_proj."
        assert f.get_slice(stem + "qweight").get_shape() == [3072, 128]
        assert f.get_slice(stem + "scales").get_shape() == [24, 1024]
    return torch.cat(weights, 1)


def cuts():
    result = {}
    for tp in (2, 4, 8, 16):
        try:
            group = _partition_group_size(128, 3072, 3072 // tp)
            result[tp] = 3072 // tp // group
        except ValueError as e:
            if "not aligned" not in str(e):
                raise
            result[tp] = "unaligned"
    return result


@torch.inference_mode()
def measure(llm, root, case):
    r = runner(llm)
    q = r.get_model().model.layers[0].self_attn.qkv_proj
    w = source(root / "int4")
    x = tensors(root / "half.pt")["x"].double()
    # Repeated rows do not enlarge the span. Fix a common absolute threshold.
    ranks = {
        n: int(torch.linalg.matrix_rank(x.repeat(24, 1)[:n], atol=1e-8, rtol=0))
        for n in [11, 32, 255, 256]
    }
    columns = [0, 1, 2047, 2048, 3071, 3072, 4095]
    probes = [0, 127, 128, 255, 256, 1023]
    stats = {}
    arrays = {"file": w}
    with set_current_vllm_config(r.vllm_config):
        for n in [255, 256]:
            # Keep the last call at the same height. Exclude padded rows.
            outputs = []
            for start in range(0, 1024, n):
                k = min(n, 1024 - start)
                basis = torch.zeros(n, 1024, device="cuda", dtype=torch.float16)
                basis[:k, start : start + k].fill_diagonal_(1)
                y = q(basis)[0].float().cpu()
                assert not y[k:].count_nonzero()
                outputs.append(y[:k])
            out = torch.cat(outputs)
            assert out.shape == w.shape == (1024, 4096) and out.isfinite().all()
            arrays[str(n)] = out
            wrong = w.clone()
            wrong[[127, 128]] = w[[128, 127]]
            stats[n] = dict(
                calls=len(outputs),
                compared=out.numel(),
                diff=delta(out, w),
                swapped=delta(out[127:129], wrong[127:129]),
                boundary=out[probes][:, columns].tolist(),
                per_projection=[
                    delta(out[:, a:b], w[:, a:b])
                    for a, b in [(0, 2048), (2048, 3072), (3072, 4096)]
                ],
            )
    with (root / (case + ".pt")).open("xb") as fp:
        torch.save(arrays, fp)
    save(
        root,
        case,
        method=type(q.quant_method).__name__,
        channels=probes,
        columns=columns,
        reference=w[probes][:, columns].tolist(),
        ranks=ranks,
        down_projection_groups=cuts(),
        runs=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["basis_marlin", "basis_awq"])
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    if a.case == "basis_awq":

        def simple(call, self, *args, **kw):
            method = call(self, *args, **kw)
            return (
                AutoAWQLinearMethod(self)
                if isinstance(method, AutoAWQMarlinLinearMethod)
                else method
            )

        hook(AutoAWQConfig, "get_quant_method", simple)
    llm = LLM(**options(a.root / "int4", dtype="float16", skip_tokenizer_init=True))
    try:
        measure(llm, a.root, a.case)
    finally:
        llm.llm_engine.engine_core.shutdown()
