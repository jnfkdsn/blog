"""Two numerical RGB inputs. Stage boundary via host bytes, single GPU, no RPC."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

SHA = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"


def packets(features):
    # Local object numbers stand for the two full identities in the manifest.
    return {(i, start): part.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            for i, f in enumerate(features) for start, part in zip((0, 12), f.split(12))}


def receive(parts, width):
    # Only these four intervals are legal under this fixed manifest.
    stored = {}
    for key, payload in parts:
        assert key in {(0, 0), (0, 12), (1, 0), (1, 12)}
        assert key not in stored and len(payload) == 12 * width * 2
        stored[key] = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(12, width)
    assert len(stored) == 4
    return torch.cat([stored[k] for k in sorted(stored)]).cuda()


def summary(ref, row, tok):
    idx = int(row.argmax())
    tv = float((ref.double().softmax(-1) - row.double().softmax(-1)).abs().sum()/2)
    return dict(top=idx, token=tok.decode([idx]), tv=tv)


@torch.inference_mode()
def run(folder, out):
    with next(folder.glob("*.safetensors")).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval().cuda()
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    proc = Qwen2VLImageProcessorPil(
        do_resize=False, patch_size=16, temporal_patch_size=2, merge_size=2,
        image_mean=[.5]*3, image_std=[.5]*3
    )
    rgb = torch.zeros(2, 3, 128, 192, dtype=torch.uint8)
    rgb[0, 0].fill_(255)
    rgb[1, 2].fill_(255)
    batch = proc(images=list(rgb), return_tensors="pt")
    grid = batch["image_grid_thw"].cuda()
    assert grid.tolist() == [[1, 8, 12]]*2
    data = dict(pixel_values=batch["pixel_values"].cuda(), image_grid_thw=grid)
    features = model.get_image_features(**data, return_dict=True).pooler_output
    assert [len(t) for t in features] == [24, 24]
    width = features[0].shape[-1]
    wire = packets(features)
    order = [(1, 0), (0, 12), (1, 12), (0, 0)]
    merged = receive([(k, wire[k]) for k in order], width)
    assert torch.equal(merged, torch.cat(features))
    # Keep each object's internal order but use completion order for the slots.
    wrong = torch.cat([merged[24:], merged[:24]])
    report = dict(weight=SHA, torch=str(torch.__version__), transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(), grid=grid.tolist(), width=width, order=order,
                  packet_bytes=len(wire[(0, 0)]), hashes=[
                      hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in rgb], cases=[])
    vision = "<|vision_start|>" + "<|image_pad|>"*24 + "<|vision_end|>"
    for n in ("一", "二", "描述"):
        question = (f"第{n}张图是什么颜色？只答一个字，红或蓝。" if n != "描述"
                    else "用两句话分别描述这两幅图的颜色。")
        text = (f"<|im_start|>user\n{vision}{vision}{question}"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ids = torch.tensor([tok.encode(text, add_special_tokens=False).ids], device="cuda")
        mm = (ids == model.config.image_token_id).long()
        assert int(mm.sum()) == 48
        model.model.rope_deltas = None
        ref = model(ids, mm_token_type_ids=mm, **data, use_cache=True, logits_to_keep=1).logits[0, -1]
        pos, delta = model.model.get_rope_index(ids, mm, image_grid_thw=grid)
        # Same row count, incorrect grid. Keep the actual features unchanged.
        alt, _ = model.model.get_rope_index(ids, mm, image_grid_thw=grid[:, [0, 2, 1]])

        def use(rows, coords, extra=None):
            embeddings = model.get_input_embeddings()(ids)
            x = embeddings.masked_scatter(mm.bool().unsqueeze(-1), rows)
            saved = model(inputs_embeds=x, position_ids=coords, use_cache=True, logits_to_keep=1)
            if extra is None:
                return saved.logits[0, -1]
            token = ref.argmax().view(1, 1)
            position = torch.full((3, 1, 1), extra, dtype=torch.long, device="cuda")
            return model(token, position_ids=position, cache=saved.cache, use_cache=True,
                         logits_to_keep=1).logits[0, -1]

        rows = [ref, use(merged, pos), use(wrong, pos), use(merged, alt)]
        assert torch.equal(rows[0], rows[1])
        cases = {key: summary(ref, row, tok)
                 for key, row in zip(("native", "restore", "swapped", "grid_only"), rows)}
        # Same chosen token, same number of cached rows. Change only the next position.
        token = ref.argmax().view(1, 1)
        model.model.rope_deltas = None
        again = model(torch.cat([ids, token], 1),
                      mm_token_type_ids=torch.cat([mm, torch.zeros_like(token)], 1),
                      **data, use_cache=False, logits_to_keep=1).logits[0, -1]
        next_rows = [again, use(merged, pos, ids.numel() + int(delta.item())),
                     use(merged, pos, ids.numel())]
        nxt = [summary(again, v, tok) for v in next_rows]
        print("next", nxt, flush=True)
        torch.save(torch.stack(next_rows).cpu(), out / f"next{len(report['cases'])+1}.pt")
        report["cases"].append(dict(question=n, ids=ids[0].tolist(), next=nxt,
            slots=mm[0].nonzero().flatten().tolist(), delta=int(delta.item()),
            coords=pos[:, 0].tolist(), alt=alt[:, 0].tolist(), **cases))
        print(n, width, cases, flush=True)
        torch.save(torch.stack(rows).cpu(), out / f"rows{len(report['cases'])}.pt")
    (out / "media.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.model, args.out)
