"""Compare a registered model with a dense, non-cached, independently evaluated first layer."""

from shared import BASE, delta, options, runner, save, hook
from port import IDS
from pathlib import Path
import argparse
import torch
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.forward_context import get_forward_context


def trace(llm):
    m = runner(llm).get_model()
    a = m.model.layers[0].self_attn
    assert type(a).__name__ == "RotateFirst"
    rows = []

    def inspect(call, positions, *args, **kw):
        rows.append(dict(pos=positions.tolist()))
        return call(positions, *args, **kw)

    def capture(mod, args):
        q, k, v = args[:3]
        ctx = get_forward_context()
        name = mod.layer_name
        rows[-1].update(
            layer=name,
            metadata=name in ctx.attn_metadata,
            slots=ctx.slot_mapping[name].tolist(),
            q=q.detach().cpu().float(),
            k=k.detach().cpu().float(),
        )

    def logits(call, x, *args, **kwargs):
        y = call(x, *args, **kwargs)
        assert len(y) == 1
        rows[-1].update(logits=y[0].detach().float().cpu())
        return y

    hook(a, "forward", inspect)
    a.attn.register_forward_pre_hook(capture)
    hook(m, "compute_logits", logits)

    def generate(ids, n):
        return list(
            llm.generate(
                [dict(prompt_token_ids=ids)],
                SamplingParams(
                    max_tokens=n, ignore_eos=True, temperature=0, detokenize=False
                ),
                use_tqdm=False,
            )[0]
            .outputs[0]
            .token_ids
        )

    selected = generate(IDS, 3)
    rows[0]["tie"] = dict(
        during_build=bool(m.config.tie_word_embeddings),
        shared=m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr(),
    )
    assert len(rows) == 3
    for step in range(3):
        generate(IDS + selected[:step], 1)
    assert len(rows) == 6
    return selected, rows


@torch.inference_mode()
def dense(model, selected):
    import transformers

    net = transformers.Qwen3ForCausalLM.from_pretrained(
        model, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    layer = net.model.layers[0].self_attn
    records = []

    def independent(hidden_states, **kw):
        # Only layer 0, one complete causal prefix, no batch padding or KV cache.
        n = hidden_states.size(1)
        assert kw.get("cache") is None and hidden_states.size(0) == 1
        freq = 1e6 ** (-torch.arange(0, 128, 2) / 128)
        angles = torch.outer(torch.arange(n).float(), freq)

        def project(proj, norm):
            x = proj(hidden_states).view(n, -1, 128)

            def rotate(x):
                a, b = x.chunk(2, -1)
                c, s = angles.cos()[:, None], angles.sin()[:, None]
                return torch.cat([c * a - s * b, s * a + c * b], -1)

            return (norm(rotate(x)) if changed else rotate(norm(x))).transpose(0, 1)

        q = project(layer.q_proj, layer.q_norm)
        k = project(layer.k_proj, layer.k_norm)
        v = layer.v_proj(hidden_states).view(n, 8, 128).transpose(0, 1)
        row.update(q=q.transpose(0, 1).flatten(1), k=k.transpose(0, 1).flatten(1))
        scores = q @ k.repeat_interleave(2, 0).transpose(-2, -1) / 128**0.5
        p = scores.masked_fill(
            torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf
        ).softmax(-1)
        out = (p @ v.repeat_interleave(2, 0)).transpose(0, 1).reshape(1, n, -1)
        return layer.o_proj(out), None

    layer.forward = independent
    for step in range(3):
        ids = torch.tensor([IDS + selected[:step]])
        pair = []
        for changed in (True, False):
            row = {}
            row["logits"] = net(ids, use_cache=False, logits_to_keep=1).logits[0, -1]
            pair.append(row)
        records.append(pair)
    return records, transformers.__version__


def score(y, ref):
    return dict(
        **delta(y, ref),
        tv=float((y.double().softmax(-1) - ref.double().softmax(-1)).abs().sum() / 2),
    )


def report(root, selected, rows, refs, version):
    steps = []
    for i, (right, old) in enumerate(refs):
        run, full = rows[i], rows[i + 3]
        assert run["metadata"] and full["metadata"]
        data = dict(
            position=run["pos"],
            slots=run["slots"],
            layer=run["layer"],
            dense_positions=full["pos"],
            selected=selected[i],
            choices=[int(x["logits"].argmax()) for x in (run, full, right, old)],
            full=score(run["logits"], full["logits"]),
            fp32=score(run["logits"], right["logits"]),
            original=score(run["logits"], old["logits"]),
        )
        for name in ("q", "k"):
            actual = run[name]
            data[name] = [delta(actual, r[name][run["pos"]]) for r in (right, old)]
            data[name + "_gap"] = [
                float(v) for v in (right[name] - old[name]).abs().amax(1)
            ]
        steps.append(data)
    with (root / "variant.pt").open("xb") as f:
        torch.save(dict(engine=rows, independent=refs), f)
    save(
        root, "variant", ids=IDS, tie=rows[0]["tie"], transformers=version, steps=steps
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["variant"])
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    ModelRegistry.register_model("RotatedLM", "rotated:RotatedLM")
    cfg = options(
        a.model,
        skip_tokenizer_init=True,
        hf_overrides=dict(architectures=["RotatedLM"], rotate_first_layers=[0]),
    )
    llm = LLM(**cfg)
    try:
        selected, rows = trace(llm)
    finally:
        llm.llm_engine.engine_core.shutdown()
    report(a.root, selected, rows, *dense(a.model, selected))
