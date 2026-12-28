"""Qwen3.5-0.8B. Test prefix reuse and branch rollback with a common next input."""

import copy
import os
import sys
from pathlib import Path
import torch

sys.path.insert(0, os.environ["XFER"])
import capture_vision as cv


def metric(x, y):
    return dict(tv=cv.tv(x, y), top=[int(v.argmax()) for v in (x, y)], changed=int((x != y).sum()))


@torch.inference_mode()
def main():
    assert cv.transformers.__version__ == "5.8.1"
    root = Path(os.environ["Q08"])
    net, info = cv.impl.Qwen3_5ForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    net = net.eval().cuda()
    assert (
        net.model.language_model.layers[0].linear_attn.chunk_gated_delta_rule
        is cv.impl.torch_chunk_gated_delta_rule
    )
    tokenizer = cv.Tokenizer.from_file(str(root / "tokenizer.json"))

    def text(s):
        return torch.tensor([tokenizer.encode(s, add_special_tokens=False).ids], device="cuda")

    def resume(cache, id, position):
        r = net(
            torch.tensor([[id]], device="cuda"),
            past_key_values=cache,
            position_ids=torch.full((3, 1, 1), position, device="cuda", dtype=torch.long),
            use_cache=True,
            logits_to_keep=1,
        )
        assert r.past_key_values is cache
        return r.logits[0, -1]

    def snapshot(c):
        return {k: v.clone() for k, v in cv.cache_fields(c)}

    def diff(c, point):
        changed = {}
        for k, x in cv.cache_fields(c):
            changed[k[1]] = changed.get(k[1], 0) + int(not torch.equal(x, point[k]))
        return changed

    # Verify one proposed input then reject a second.
    x = text("The colours of the flag are red, white and")
    base = net(x, use_cache=True, logits_to_keep=1)
    n = x.shape[1]
    first = int(base.logits[0, -1].argmax())
    cache = base.past_key_values
    start = copy.deepcopy(cache)
    second = resume(cache, first, n)
    good, bad = second.float().topk(2).indices.tolist()
    safe = snapshot(cache)
    desc = {}
    for (_, k), v in safe.items():
        row = desc.setdefault(k, dict(shape=list(v.shape), dtype=str(v.dtype), count=0, size=0))
        row["count"] += 1
        row["size"] += v.nbytes
    reference = copy.deepcopy(cache)
    gold = resume(reference, good, n + 1)
    after = snapshot(reference)
    rejected = copy.deepcopy(cache)
    resume(rejected, bad, n + 1)
    rejected.crop(n + 1)
    assert rejected.get_seq_length() == n + 1
    trials = {}
    for fault, repair in [
        ("crop", ()),
        ("repair conv", ("conv_states",)),
        ("repair matrix", ("recurrent_states",)),
        ("repair both", ("conv_states", "recurrent_states")),
        ("shift one", ("recurrent_states",)),
    ]:
        cur = copy.deepcopy(rejected)
        for k, v in cv.cache_fields(cur):
            if k[1] in repair:
                v.copy_(safe[k])
            elif fault == "shift one" and k[1] == "conv_states":
                # After a single rejected step (b,c,d,e) still contains
                # the three historical inputs needed by the next window.
                assert v.shape[-1] == 4 and torch.equal(v[..., :3], safe[k][..., 1:])
                v[..., 1:].copy_(v[..., :3].clone())
                v[..., 0].zero_()
        before = diff(cur, safe)
        result = metric(resume(cur, good, n + 1), gold)
        trials[fault] = dict(before=before, result=result, after=diff(cur, after))
    assert trials["shift one"]["result"]["changed"] == 0
    assert not any(trials["shift one"]["after"].values())
    resume(start, first, n)
    assert not any(diff(start, safe).values())
    assert torch.equal(resume(start, good, n + 1), gold)
    assert trials["repair both"]["result"]["changed"] == 0
    assert trials["crop"]["result"]["tv"] > 0
    state = dict(n=n, first=first, correct=good, rejected=bad, fields=desc, trials=trials)
    print(state, flush=True)
    # Two shapes with equal merged row counts, plus a different row count.
    net.model.rope_deltas = None
    processor = cv.Qwen2VLImageProcessorPil(
        do_resize=False,
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    previous = None
    first_prompt = None
    vision = []
    for h, w in [(128, 192), (96, 256), (128, 256)]:
        pixels = torch.zeros(3, h, w, dtype=torch.uint8)
        pixels[0, :, : w // 2] = 255
        pixels[2, :, w // 2 :] = 255
        batch = processor(images=pixels, return_tensors="pt")
        data = {k: batch[k].cuda() for k in ("pixel_values", "image_grid_thw")}
        grid = data["image_grid_thw"]
        rows = h * w // 1024
        x = text("Look: <|vision_start|>" + "<|image_pad|>" * rows + "<|vision_end|> Left colour:")
        mm = (x == net.config.image_token_id).long()
        assert int(mm.sum()) == rows
        pos, delta = net.model.get_rope_index(x, mm, image_grid_thw=grid)
        next_pos = int(pos.max()) + 1
        features = net.get_image_features(**data, return_dict=True).pooler_output[0]
        embeds = net.get_input_embeddings()(x)
        merged = embeds.masked_scatter(mm.bool().unsqueeze(-1), features.to(embeds.dtype))
        net.model.rope_deltas = None
        native = net(x, mm_token_type_ids=mm, **data, use_cache=True, logits_to_keep=1)

        def run(p):
            return net(inputs_embeds=merged, position_ids=p, use_cache=True, logits_to_keep=1)

        control = run(pos)
        expected = control.logits[0, -1]
        assert torch.equal(native.logits[0, -1], expected)
        token = int(expected.argmax())
        nxt = resume(control.past_key_values, token, next_pos)
        assert torch.equal(nxt, resume(native.past_key_values, token, next_pos))
        row = dict(
            pixels=[h, w],
            grid=grid[0].tolist(),
            features=list(features.shape),
            submitted=x.shape[1],
            delta=int(delta),
            next_pos=next_pos,
            forced=token,
            coords=pos[:, 0, mm[0].bool()].tolist(),
        )
        if previous is not None and previous[0].shape == pos.shape:
            stale, old_next = previous
            wrong = run(stale)
            row["wrong_prompt"] = metric(wrong.logits[0, -1], expected)
            row["wrong_both"] = metric(resume(wrong.past_key_values, token, old_next), nxt)
            old_position = resume(run(pos).past_key_values, token, old_next)
            row["wrong_next"] = metric(old_position, nxt)
            # Interleave two independent direct forwards on the same module.
            # Keep the second request's cache, prefill the first again, then
            # resume the second with and without request-specific positions.
            assert first_prompt is not None
            bx, bmm, bdata = first_prompt
            new_cache = net(
                x, mm_token_type_ids=mm, **data, use_cache=True, logits_to_keep=1
            ).past_key_values
            own_delta = int(net.model.rope_deltas)

            def implicit():
                return net(
                    torch.tensor([[token]], device="cuda"),
                    past_key_values=copy.deepcopy(new_cache),
                    use_cache=True,
                    logits_to_keep=1,
                ).logits[0, -1]

            assert torch.equal(implicit(), nxt)
            net(bx, mm_token_type_ids=bmm, **bdata, use_cache=True, logits_to_keep=1)
            auto = implicit()
            explicit = resume(new_cache, token, next_pos)
            row["interleaved"] = dict(
                deltas=[own_delta, int(net.model.rope_deltas)],
                implicit=metric(auto, nxt),
                explicit=metric(explicit, nxt),
            )
            assert torch.equal(auto, old_position)
            assert torch.equal(explicit, nxt)
            assert row["wrong_prompt"]["tv"] > 0 and row["wrong_next"]["tv"] > 0
        if x.shape[1] == 40:
            # A deliberate fault: process zero embeddings as valid continuation
            # inputs, discard their logits and shorten only the KV cache.
            length = x.shape[1]
            zero = merged.new_zeros(1, 8, merged.shape[-1])
            extra = (
                torch.arange(next_pos, next_pos + 8, device=x.device).view(1, 1, 8).expand(3, 1, 8)
            )
            origin = run(pos).past_key_values
            before_zero = snapshot(origin)

            def inspect(c):
                assert c.get_seq_length() == length + 8
                c.crop(length)
                assert c.get_seq_length() == length
                changed = diff(c, before_zero)
                corrected = copy.deepcopy(c)
                for key, value in cv.cache_fields(corrected):
                    if key[1] in ("conv_states", "recurrent_states"):
                        value.copy_(before_zero[key])
                return dict(
                    before=changed,
                    cropped=metric(resume(c, token, next_pos), nxt),
                    repaired=metric(resume(corrected, token, next_pos), nxt),
                )

            split = net(
                inputs_embeds=zero,
                position_ids=extra,
                use_cache=True,
                past_key_values=copy.deepcopy(origin),
                logits_to_keep=1,
            )
            whole = net(
                inputs_embeds=torch.cat((merged, zero), dim=1),
                position_ids=torch.cat((pos, extra), dim=-1),
                use_cache=True,
                logits_to_keep=9,
            )
            data48 = dict(
                extra=8,
                current=metric(whole.logits[0, 0], expected),
                together=inspect(whole.past_key_values),
                split=inspect(split.past_key_values),
            )
            assert data48["split"]["repaired"]["changed"] == 0
            assert data48["split"]["cropped"]["tv"] > 0
            row["padding"] = data48
        if previous is None:
            first_prompt = x, mm, data
        previous = pos, next_pos
        vision.append(row)
        print(row, flush=True)
    cv.save(
        Path(os.environ["RUN_DIR"]) / "mixed.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=cv.transformers.__version__,
            revision=cv.REV,
            state=state,
            vision=vision,
        ),
    )


if __name__ == "__main__":
    main()
