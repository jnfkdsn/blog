"""Compare equivalent schedules outside timing, first in BF16, then in FP32."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils.parametrize import register_parametrization

from engine.qwen3 import Forward
from measure import CASES, groups, load


class FloatWeight(torch.nn.Module):
    """Upcast the same checkpoint on use without keeping two copies of the model."""

    def forward(self, weight):
        return weight.float()


def compare_schedules(net, tokens, key):
    seg = groups(net, tokens, CASES[key], 256)
    first = net.model.layers[0]
    a = first.self_attn
    points = {
        "q_input": first.input_layernorm,
        "q_projection": a.q_proj,
        "q": a.q_norm,
        "k": a.k_norm,
        "v": a.v_proj,
        "attention": a.o_proj,
        "out": a.o_proj,
        "mlp": first.mlp,
    }
    trace = defaultdict(list)

    def record(name):
        def save(module, inputs, result):
            value = inputs[0] if name == "attention" else result
            trace[name].append(value.clone())

        return save

    handles = [m.register_forward_hook(record(name)) for name, m in points.items()]
    try:
        joint = Forward(seg)(net).float()
        saved = [g.store[:, :, :, :, s:t].float().clone() for g, s, t in seg]
        for g, s, t in seg:
            g.store[:, :, :, :, s:t].fill_(float("nan"))
        if key == "last":
            for i in range(0, 128, 32):
                out = Forward([(seg[0][0], i, i + 32)], "last" if i == 96 else "none")(net)
        else:
            out = torch.cat([Forward([part])(net) for part in seg])
    finally:
        for handle in handles:
            handle.remove()
    changes = {
        name: int((rows[0] != torch.cat(rows[1:])).sum())
        for name, rows in trace.items()
    }
    delta = (joint.softmax(-1) - out.float().softmax(-1)).abs().sum(-1) / 2
    by_group = []
    for (g, s, t), ref in zip(seg, saved):
        diff = (g.store[:, :, :, :, s:t].float() - ref).flatten(1)
        if not torch.isfinite(diff).all() or not torch.isfinite(delta).all():
            raise ValueError("missing or nonfinite suffix or output")
        by_group.append(
            {
                "relative_l2": float(diff.norm() / ref.norm()),
                "layers": (diff.norm(dim=1) / ref.flatten(1).norm(dim=1)).tolist(),
            }
        )
    return dict(
        key=key,
        pair="chunk32" if key == "last" else key.replace("mix", "split"),
        layer0_changed_elements=changes,
        max_tv=float(delta.max()),
        same_top=torch.equal(joint.argmax(-1), out.argmax(-1)),
        suffix_kv=by_group,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    net, tokens, meta = load(args.folder)
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(meta, ensure_ascii=False), file=out)
        for mode, backend in (
            ("bf16-flash", SDPBackend.FLASH_ATTENTION),
            ("bf16-math", SDPBackend.MATH),
            ("fp32-math", SDPBackend.MATH),
        ):
            if mode == "fp32-math":
                torch.backends.cuda.matmul.fp32_precision = "ieee"
                for module in list(net.modules()):
                    if "weight" in dict(module.named_parameters(recurse=False)):
                        register_parametrization(
                            module, "weight", FloatWeight(), unsafe=True
                        )
            with sdpa_kernel(backend):
                for key in ("last", "mix4", "mix8"):
                    result = compare_schedules(net, tokens, key)
                    print(json.dumps(dict(mode=mode, **result)), file=out, flush=True)
                    print(mode, key, result["max_tv"], result["suffix_kv"][0]["relative_l2"])


if __name__ == "__main__":
    main()
