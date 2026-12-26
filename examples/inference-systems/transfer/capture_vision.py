"""Qwen3.5: compare a feature hit, a miss and a wrong hit on a numerical input."""

import hashlib
import sys
import time
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
)
from transformers.models.qwen3_5 import modeling_qwen3_5 as impl
from trial_files import save

REV = "2fc06364715b967f1860aea9cf38778875588b17"
SHA = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
CASES = [
    ("text", 0, 0, 0),
    ("wide", 256, 384, 0),
    ("square", 384, 384, 0),
    ("strip", 256, 576, 0),
    ("blue", 256, 384, 2),
]


def elapsed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    output = fn()
    torch.cuda.synchronize()
    return output, (time.perf_counter() - t) * 1000


def cache_fields(cache):
    for i, layer in enumerate(cache.layers):
        for field in ("keys", "values", "conv_states", "recurrent_states"):
            x = getattr(layer, field, None)
            if x is not None:
                yield (i, field), x


def tv(x, y):
    return float((x.double().softmax(-1) - y.double().softmax(-1)).abs().sum() / 2)


@torch.inference_mode()
def main(folder, output, coordinates=False):
    assert transformers.__version__ == "5.8.1"
    with next(folder.glob("*.safetensors")).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    net, info = impl.Qwen3_5ForConditionalGeneration.from_pretrained(
        folder,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    net = net.eval().to("cuda")
    cfg = net.config
    assert (
        net.model.language_model.layers[0].linear_attn.chunk_gated_delta_rule
        is impl.torch_chunk_gated_delta_rule
    )
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    processor = Qwen2VLImageProcessorPil(
        do_resize=False,
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    result = dict(
        revision=REV,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        cases={},
    )
    old = None
    for name, h, w, ch in CASES:
        data, vision, rows = {}, "", 0
        if h:
            # A spatially constant numerical fixture, with the same tensor shape
            # for wide and blue. Preprocessing is outside both timed paths.
            rgb = torch.zeros(3, h, w, dtype=torch.uint8)
            rgb[ch].fill_(255)
            batch = processor(images=rgb, return_tensors="pt")
            data = {k: batch[k].to("cuda") for k in ("pixel_values", "image_grid_thw")}
            grid = data["image_grid_thw"]
            assert grid.tolist() == [[1, h // 16, w // 16]]
            rows = h * w // 1024
            vision = "<|vision_start|>" + "<|image_pad|>" * rows + "<|vision_end|>"
        prompt = (
            "<|im_start|>user\n" + vision + "图中是什么颜色？只答一个字，红或蓝。"
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        x = torch.tensor([ids(prompt)], device="cuda")
        mm = (x == cfg.image_token_id).long()
        assert int(mm.sum()) == rows

        def encode():
            return net.get_image_features(**data, return_dict=True).pooler_output[0]

        def native():
            return net(x, mm_token_type_ids=mm, **data, use_cache=True, logits_to_keep=1)

        def reuse(hidden):
            # The cache lookup supplies just the merged features. Recompute
            # position coordinates, embedding insertion and the entire decoder.
            positions, _ = net.model.get_rope_index(x, mm, image_grid_thw=grid)
            embeds = net.get_input_embeddings()(x)
            merged = embeds.masked_scatter(mm.bool().unsqueeze(-1), hidden.to(embeds.dtype))
            return net(
                inputs_embeds=merged, position_ids=positions, use_cache=True, logits_to_keep=1
            )

        net.model.rope_deltas = None
        base = native()
        ref = base.logits[0, -1]
        entry = dict(
            ids=x[0].tolist(),
            pixels=[h, w],
            patches=h * w // 256,
            merged=rows,
            argmax=int(ref.argmax()),
            answer=tok.decode([int(ref.argmax())]),
        )
        sizes = {}
        for (_, k), v in cache_fields(base.past_key_values):
            sizes[k] = sizes.get(k, 0) + v.nbytes
        entry["state"] = sizes
        ops = {"fresh": lambda: native().logits[0, -1].argmax()}
        if h:
            feature = encode()
            pos, delta = net.model.get_rope_index(x, mm, image_grid_thw=grid)
            warm = reuse(feature)
            other = dict(cache_fields(warm.past_key_values))
            assert len(other) == 48
            for key, value in cache_fields(base.past_key_values):
                assert torch.equal(other[key], value)
            assert torch.equal(ref, warm.logits[0, -1])
            entry.update(
                feature=feature.nbytes,
                next_pos=int(pos.max()) + 1,
                delta=int(delta.item()),
                equal_fields=len(other),
            )

            # Consume the same token in both states with request-local coordinates.
            def successor(out, coordinate):
                return net(
                    ref.argmax().view(1, 1),
                    past_key_values=out.past_key_values,
                    position_ids=pos.new_full((3, 1, 1), coordinate),
                    use_cache=True,
                    logits_to_keep=1,
                ).logits[0, -1]

            if coordinates:
                # A successor mutates its input cache, including the fixed-size states.
                before = {k: x.clone() for k, x in other.items()}
            next_pos = entry["next_pos"]
            gold = successor(base, next_pos)
            assert torch.equal(gold, successor(warm, next_pos))
            if coordinates:
                entry["types"] = {k: str(v.dtype) for (_, k), v in other.items()}
                entry["equal_logits"] = entry["equal_successor"] = True
                entry["tests"] = []
                for trial in (len(entry["ids"]), 38 if next_pos == 44 else 44):
                    # Rebuild a fresh identical state. Only the next coordinate changes.
                    retry = reuse(feature)
                    assert torch.equal(ref, retry.logits[0, -1])
                    fields = dict(cache_fields(retry.past_key_values))
                    assert fields.keys() == before.keys()
                    assert all(torch.equal(fields[k], v) for k, v in before.items())
                    experimental = successor(retry, trial)
                    delta_logits = (gold.float() - experimental.float()).abs()
                    ix = int(delta_logits.argmax())
                    entry["tests"].append(
                        dict(
                            position=trial,
                            tv=tv(gold, experimental),
                            equal_before=len(fields),
                            max_abs=float(delta_logits[ix]),
                            max_index=ix,
                            at_max=[
                                float(j.double().softmax(-1)[ix]) for j in (gold, experimental)
                            ],
                            confidence=[
                                float(j.double().softmax(-1).max())
                                for j in (gold, experimental)
                            ],
                            top=[int(j.argmax()) for j in (gold, experimental)],
                        )
                    )
            if name == "wide":
                old = (x.clone(), feature.clone())
            if name == "blue":
                assert torch.equal(x, old[0])
                wrong = reuse(old[1]).logits[0, -1]
                entry.update(
                    stale_tv=tv(wrong, ref), stale_answer=tok.decode([int(wrong.argmax())])
                )
            ops.update(vision=encode, hit=lambda: reuse(feature).logits[0, -1].argmax())
        if coordinates:
            result["cases"][name] = entry
            print(name, entry.get("tests"), flush=True)
            continue
        timings = {k: [] for k in ops}
        for k, op in ops.items():
            op()
        for n in range(9):
            for key in list(ops)[n % len(ops) :] + list(ops)[: n % len(ops)]:
                out, t = elapsed(ops[key])
                timings[key].append(t)
                if key != "vision":
                    assert int(out) == entry["argmax"]
        entry["ms"] = timings
        result["cases"][name] = entry
        print(name, len(entry["ids"]), entry["answer"], entry["state"], flush=True)
    save(output, result)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--coordinates" in sys.argv[3:])
