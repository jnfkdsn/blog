"""Run the image and language paths with local Qwen3.5-0.8B weights on CPU."""

import argparse
from tokenizers import Tokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment
from pathlib import Path
import json
import torch
import transformers
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
)
from transformers.models.qwen3_5 import modeling_qwen3_5 as impl


def batch(h, w, gray=128):
    # Constant numeric input, no resizing or chat template.
    x = processor(
        images=torch.full((3, h, w), gray, dtype=torch.uint8), return_tensors="pt"
    )
    assert x["pixel_values"].shape == (256, 1536)
    return dict(pixel_values=x["pixel_values"], image_grid_thw=x["image_grid_thw"])


def tv(p, q):
    return (p.double().softmax(-1) - q.double().softmax(-1)).abs().sum().item() / 2


@torch.no_grad()
def compare(h, w):
    kw = batch(h, w)
    pos, delta = model.model.get_rope_index(
        ids, mm, image_grid_thw=kw["image_grid_thw"]
    )
    end = 1 + max(h, w) // 32
    assert (pos[:, 0, 65:] == torch.arange(end, end + 3)).all()
    assert delta.item() == end - 65
    print(
        h,
        w,
        "grid",
        kw["image_grid_thw"].tolist(),
        "end,32,33",
        pos[:, 0, 65:].tolist(),
        "delta",
        delta.item(),
    )
    whole = model(
        input_ids=ids, mm_token_type_ids=mm, use_cache=False, logits_to_keep=1, **kw
    ).logits[0, -1]

    def append(position_ids):
        # Rebuild the complete state so no branch shares mutable state with a previous one.
        pre = model(
            input_ids=ids[:, :-1],
            mm_token_type_ids=mm[:, :-1],
            use_cache=True,
            logits_to_keep=1,
            **kw,
        )
        assert pre.past_key_values.get_seq_length() == 67
        assert torch.equal(pre.rope_deltas, delta)
        return model(
            input_ids=ids[:, -1:],
            past_key_values=pre.past_key_values,
            position_ids=position_ids,
            use_cache=True,
        ).logits[0, -1]

    default = append(None)
    manual = append(pos[:, :, -1:])
    wrong = append(torch.full_like(pos[:, :, -1:], 67))
    # Cross-use the OTHER grid's delta, still with this very same prefill.
    stale = append(torch.full_like(pos[:, :, -1:], 19 if h == 256 else 11))
    assert torch.equal(default, manual) and tv(whole, default) < 1e-5
    assert min(tv(default, wrong), tv(default, stale)) > 1e-4
    print(
        "TV full/append %.9g, default/correct %.9g, default/row %.9g, default/other_delta %.9g"
        % tuple(
            tv(a, b)
            for a, b in [
                (whole, default),
                (default, manual),
                (default, wrong),
                (default, stale),
            ]
        )
    )
    print(
        "top-1 whole, default, explicit, row, other_delta",
        [x.argmax().item() for x in (whole, default, manual, wrong, stale)],
    )


@torch.no_grad()
def interleave():
    # Keep A's real cache. Only the model instance is reused for another request.
    def prefix(h, w):
        out = model(
            input_ids=ids[:, :-1], mm_token_type_ids=mm[:, :-1],
            use_cache=True, logits_to_keep=1, **batch(h, w),
        )
        assert out.past_key_values.get_seq_length() == 67
        return out

    reference = None
    for mode, coordinate in [("A", 11), ("A/B", 19), ("A/B/restore", 11)]:
        a = prefix(256, 256)
        saved = a.rope_deltas.clone()
        if mode != "A":
            b = prefix(128, 512)
            assert b.past_key_values is not a.past_key_values
            assert model.model.rope_deltas.item() == -48
        if mode.endswith("/restore"):
            model.model.rope_deltas = saved
        seen = []
        hook = model.model.language_model.rotary_emb.register_forward_pre_hook(
            lambda _, args: seen.append(args[1][:, 0, -1].tolist())
        )
        try:
            z = model(
                input_ids=ids[:, -1:], past_key_values=a.past_key_values,
                use_cache=True,
            ).logits[0, -1]
        finally:
            hook.remove()
        assert seen == [[coordinate] * 3]
        if reference is None:
            reference = z
        gap = tv(reference, z)
        print("before appending to A:", mode, "rotary", seen[0], "TV %.9g" % gap)
        if coordinate == 11:
            assert torch.equal(z, reference)
        else:
            assert gap > 1e-4


def encode(text):
    return tok.encode(text, add_special_tokens=False).ids


def prompt(side):
    question = side + "半边是什么颜色？只回答一个字，红或蓝。"
    messages = [
        dict(
            role="user", content=[dict(type="image"), dict(type="text", text=question)]
        )
    ]
    text = template.render(
        messages=messages, add_generation_prompt=True, enable_thinking=False
    )

    assert text == (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    text = text.replace("<|image_pad|>", "<|image_pad|>" * 64)
    seq = encode(text)
    assert seq.count(config.image_token_id) == 64
    assert encode(text + "红") == seq + red and encode(text + "蓝") == seq + blue
    return torch.tensor([seq])


@torch.no_grad()
def measure():
    for r, side in enumerate("左右"):
        s = prompt(side)
        mm = (s == config.image_token_id).long()
        for j, x in enumerate(inputs):
            result = model(
                input_ids=s,
                mm_token_type_ids=mm,
                pixel_values=x["pixel_values"],
                image_grid_thw=x["image_grid_thw"],
                logits_to_keep=1,
                use_cache=False,
            )
            z = result.logits[0, -1].double()
            p = z.softmax(0)
            best = int(z.argmax())
            margin = float(z[red] - z[blue])
            print(
                side,
                colors[j],
                "rows",
                s.numel(),
                "argmax",
                best,
                repr(tok.decode([best])),
                "p(red),p(blue)",
                p[red + blue].tolist(),
                "log-odds red/blue",
                round(margin, 6),
                "expected",
                colors[j][r],
            )


@torch.no_grad()
def edges():
    # The red and blue halves keep their majority colors, but BOTH edge strips switch.
    for width in [1, 16, 32, 48]:
        t = samples[0].clone()
        t[:, :, :width] = samples[1][:, :, :width]
        t[:, :, -width:] = samples[1][:, :, -width:]
        assert torch.equal(t.sum((1, 2)), samples[0].sum((1, 2)))
        inp = processor(images=t, return_tensors="pt")
        for side in "左右":
            seq = prompt(side)
            z = (
                model(
                    input_ids=seq,
                    mm_token_type_ids=(seq == config.image_token_id).long(),
                    pixel_values=inp["pixel_values"],
                    image_grid_thw=inp["image_grid_thw"],
                    logits_to_keep=1,
                    use_cache=False,
                )
                .logits[0, -1]
                .double()
            )
            p = z.softmax(0)
            print(
                "edge",
                width,
                side,
                "top",
                repr(tok.decode([int(z.argmax())])),
                "p(red),p(blue)",
                p[red + blue].tolist(),
            )


def supervise():
    s = prompt("左")
    seq = torch.cat([s, torch.tensor([red])], dim=1)
    labels = torch.full_like(seq, -100)
    labels[0, -1] = red[0]
    kw = dict(
        input_ids=seq,
        mm_token_type_ids=(seq == config.image_token_id).long(),
        pixel_values=inputs[0]["pixel_values"],
        image_grid_thw=inputs[0]["image_grid_thw"],
        labels=labels,
        use_cache=False,
    )
    merger = model.model.visual.merger
    merger.requires_grad_(True)
    saved = []

    def observe(m, x, y):
        y.retain_grad()
        saved.append(y)

    h = merger.register_forward_hook(observe)
    out = model(**kw)
    h.remove()
    out.loss.backward()
    logits = out.logits[0, -2:].detach()
    nll = -logits.log_softmax(-1)[:, red[0]]
    torch.testing.assert_close(nll[0], out.loss.detach(), atol=1e-7, rtol=1e-6)
    nll64 = -logits.double().log_softmax(-1)[:, red[0]]
    print(
        "NLL FP64 on fixed logits",
        nll64.tolist(),
        "FP32 subtract",
        float(logits[0].logsumexp(0) - logits[0, red[0]]),
    )
    grad = saved[0].grad
    bias = merger.linear_fc2.bias.grad
    torch.testing.assert_close(grad.sum(0), bias)
    assert grad.shape == (64, 1024) and (grad.norm(dim=-1) > 0).all()
    assert model.get_input_embeddings().weight.grad is None
    print(
        "label",
        seq.size(1) - 1,
        "loss",
        out.loss.item(),
        "nll previous/same",
        nll.tolist(),
    )
    print(
        "grad",
        list(grad.shape),
        grad.norm().item(),
        "rows with grad",
        int((grad.norm(dim=-1) > 0).sum()),
        "bias",
        bias.norm().item(),
        "max bias error",
        (grad.sum(0) - bias).abs().max().item(),
    )
    h = merger.register_forward_hook(lambda m, x, y: y.detach())
    same = model(**kw)
    h.remove()
    assert torch.equal(out.loss.detach(), same.loss) and not same.loss.requires_grad
    print("detach", same.loss.item(), same.loss.requires_grad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path, help="local directory for Qwen3.5-0.8B")
    parser.add_argument("--case", choices=["position", "answer", "all"], default="all")
    args = parser.parse_args()
    folder = args.model
    torch.set_num_threads(4)
    torch.manual_seed(0)
    print("Qwen3.5-0.8B CPU eager", torch.__version__, transformers.__version__)
    if transformers.__version__ != "5.8.1":
        raise RuntimeError("Use transformers==5.8.1 for this API")
    assert not (
        impl.causal_conv1d_fn or impl.chunk_gated_delta_rule or impl.FusedRMSNormGated
    )
    model, status = impl.Qwen3_5ForConditionalGeneration.from_pretrained(
        folder,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not any(
        status.get(k) for k in ["missing_keys", "mismatched_keys", "unexpected_keys"]
    )
    model.eval().requires_grad_(False)
    config = model.config
    options = json.loads((folder / "preprocessor_config.json").read_text())
    processor = Qwen2VLImageProcessorPil(
        **{k: v for k, v in options.items() if "processor" not in k}
    )
    ids = torch.tensor(
        [
            [config.vision_start_token_id]
            + [config.image_token_id] * 64
            + [config.vision_end_token_id, 32, 33]
        ]
    )
    mm = (ids == config.image_token_id).long()

    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    chat = json.loads((folder / "tokenizer_config.json").read_text())["chat_template"]
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string(chat)

    red, blue = (encode(c) for c in ["红", "蓝"])
    assert len(red) == len(blue) == 1
    print("target ids", red, blue)

    # Intervene on the width axis of the numerical inputs while preserving channel histograms.
    x = torch.zeros(3, 256, 256, dtype=torch.uint8)
    x[0, :, :128] = 255
    x[2, :, 128:] = 255
    samples = [x, x.flip(2)]
    assert torch.equal(samples[0].sum((1, 2)), samples[1].sum((1, 2)))
    colors = ["红蓝", "蓝红", "红红", "蓝蓝"]
    samples.extend([x[:, :, :128].repeat(1, 1, 2), x[:, :, 128:].repeat(1, 1, 2)])
    for i, pair in enumerate(colors):
        for j, c in enumerate(pair):
            band = samples[i][:, :, 128 * j:128 * (j + 1)]
            assert torch.equal(band, samples[2 if c == "红" else 3][:, :, :128])
    inputs = [processor(images=t, return_tensors="pt") for t in samples]
    assert all(t["image_grid_thw"].tolist() == [[1, 16, 16]] for t in inputs)

    if args.case in ("position", "all"):
        compare(256, 256)
        compare(128, 512)
        interleave()
    if args.case in ("answer", "all"):
        measure()
        edges()
        supervise()
