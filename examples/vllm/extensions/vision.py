"""Separate the preprocessing cache, the encoder and the hybrid prefix cache."""

from shared import BASE, options, save, runner, hook
from vllm import LLM, SamplingParams
from PIL import Image
from pathlib import Path
import torch
import numpy as np
import argparse, hashlib


def image(width, height, flip):
    # Two deterministic arrays with identical dimensions, no external assets.
    y, x = np.indices((height, width))
    v = np.stack([x % 256, y % 256, (2 * x + y) % 256], axis=-1).astype(np.uint8)
    return Image.fromarray(255 - v if flip else v)


def digest(x):
    return hashlib.sha256(
        x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def collect(llm, root):
    r = runner(llm)
    state = r.model_state
    e = state.encoder_runner
    m = r.get_model()
    tok = llm.get_tokenizer()
    mark = [
        tok.convert_tokens_to_ids(f"<|{t}|>")
        for t in ["vision_start", "image_pad", "vision_end"]
    ]
    processor = llm.llm_engine.renderer.mm_processor_cache
    trials = {}
    features = {}
    prob = {}
    sched = llm.llm_engine.engine_core.engine_core.scheduler

    coordinator = sched.kv_cache_manager.coordinator

    def lookup(call, *a, **kw):
        _, hits = coordinator.find_longest_cache_hit_per_group(*a, **kw)
        result = call(*a, **kw)
        trace["lookup"] = dict(per_group=list(hits), common=result[1])
        return result

    hook(coordinator, "find_longest_cache_hit", lookup)

    def plan(
        call,
        request,
        num_computed_tokens,
        num_new_tokens,
        encoder_compute_budget,
        *a,
        **kw,
    ):
        z = call(
            request,
            num_computed_tokens,
            num_new_tokens,
            encoder_compute_budget,
            *a,
            **kw,
        )
        trace["plans"].append(
            dict(
                start=num_computed_tokens,
                n=z[1],
                budget=encoder_compute_budget,
                left=z[2],
                media=list(z[0]),
            )
        )
        return z

    hook(sched, "_try_schedule_encoder_inputs", plan)

    def execute(call, batch):
        ys = call(batch)
        for x in ys:
            features[shape, flip] = x.detach().clone()
            assert len(x) == 64
            trace["enc"].append(
                dict(
                    shape=list(x.shape),
                    digest=digest(x),
                    slices=[digest(x[:32]), digest(x[32:])],
                )
            )
        return ys

    def gather(call, *a, **kw):
        outputs, mask = call(*a, **kw)
        for req, fs in e.encoder_cache.mm_features.items():
            for item in fs:
                trace["placeholder"] = [
                    item.mm_position.offset,
                    item.mm_position.length,
                ]
                trace["identity"] = item.identifier
        trace["chunks"][-1].update(
            selected=int(mask.sum()), parts=[len(x) for x in outputs]
        )
        return outputs, mask

    def embed(call, ids, media, mask):
        value = call(ids, media, mask)
        chunk = trace["chunks"][-1]
        picked = value[: len(ids)][mask.to(value.device)]
        a = chunk["first"]
        u, v = max(a, 544), min(a + len(ids), 608)
        assert mask.nonzero().flatten().tolist() == list(range(u - a, v - a))
        if media:
            assert torch.equal(picked, features[shape, flip][u - 544 : v - 544])
            assert torch.equal(picked, torch.cat(media))
            chunk.update(rows=digest(picked))
        return value

    def prepare(call, schedule, b, *rest):
        trace["chunks"].append(
            dict(
                length=b.num_tokens,
                first=int(b.positions[0]),
                scheduled=sum(map(len, schedule.values())),
            )
        )
        return call(schedule, b, *rest)

    def run_model(call, *args, **kwargs):
        pos = kwargs.get("positions")
        if pos is not None:
            t = trace["chunks"][-1]
            pts = {t["first"], t["first"] + t["length"] - 1}
            pts.update(
                i
                for i in [543, 544, 545, 552, 560, 575, 576, 607, 608]
                if t["first"] <= i < t["first"] + t["length"]
            )
            t["axes"] = {
                str(i): pos[..., i - t["first"]].tolist()
                for i in sorted(pts)
                if t["first"] <= i < t["first"] + t["length"]
            }
        return call(*args, **kwargs)

    def vision_input(call, **kwargs):
        trace["grid"] = kwargs["image_grid_thw"].tolist()
        trace["pixels"] = list(kwargs["pixel_values"].shape)
        return call(**kwargs)

    def logits(call, *args, **kwargs):
        z = call(*args, **kwargs)
        prob[name] = z[-1].float().softmax(-1).cpu()
        trace["top"] = torch.topk(z[-1], 3).indices.tolist()
        return z

    hook(e, "execute_mm_encoder", execute)
    hook(e, "gather_mm_embeddings", gather)
    hook(e, "get_inputs_embeds", embed)
    hook(state, "prepare_inputs_embeds", prepare)
    hook(m, "forward", run_model)
    hook(m, "embed_multimodal", vision_input)
    hook(m, "compute_logits", logits)
    for name, change, flip, shape, reset in [
        ("first", False, False, (256, 256), None),
        ("again", False, False, (256, 256), None),
        ("tail", False, False, (256, 256), None),
        ("cold_tail", False, False, (256, 256), "encoder"),
        ("text", True, False, (256, 256), None),
        ("pixels", True, True, (256, 256), None),
        ("wide", True, False, (512, 128), None),
        ("clear_kv", False, False, (256, 256), "kv"),
        ("clear_encoder", False, False, (256, 256), "both"),
        ("full_tail", False, False, (256, 256), "both"),
    ]:
        if reset in ("both", "kv"):
            assert llm.reset_prefix_cache()
        if reset in ("both", "encoder"):
            llm.reset_encoder_cache()
        trace = trials[name] = dict(
            enc=[], chunks=[], plans=[], change=change, flip=flip, size=list(shape)
        )
        ids = [41 if change else 42] + [16] * 542 + mark + [17] * 80
        if name in ("tail", "cold_tail", "full_tail"):
            ids[-80] = 18 if name != "cold_tail" else 19
        before = processor.make_stats()
        req = dict(
            prompt_token_ids=ids, multi_modal_data=dict(image=image(*shape, flip))
        )
        out = llm.generate(
            [req], SamplingParams(max_tokens=1, temperature=0), use_tqdm=False
        )[0]
        after = processor.make_stats()
        new_ids = out.prompt_token_ids
        assert new_ids == ids[:544] + [mark[1]] * 64 + ids[545:]
        trace.update(
            tail=ids[-80],
            pre=[after.total - before.total, after.hits - before.hits],
            hit=out.num_cached_tokens,
            length=len(new_ids),
            result=list(out.outputs[0].token_ids),
            resident=len(e.encoder_cache),
        )
        print(name, str(trace)[:400])
    cc = r.cache_config
    layout = {
        k: getattr(cc, k)
        for k in [
            "cache_hit_alignment_tokens",
            "hash_block_size",
            "mamba_block_size",
            "prefix_cache_retention_interval",
        ]
    }
    layout.update(
        budget=llm.llm_engine.vllm_config.scheduler_config.encoder_cache_size,
        managers=[type(m).__name__ for m in coordinator.single_type_managers],
        groups=[g.block_size for g in r.kv_cache_config.kv_cache_groups],
    )
    save(
        root,
        "vision",
        layout=layout,
        tv={
            a + "-" + b: float((prob[a] - prob[b]).abs().sum() / 2)
            for a, b in [
                ("first", "again"),
                ("text", "pixels"),
                ("tail", "full_tail"),
                ("first", "clear_encoder"),
            ]
        },
        marks=mark,
        runner=type(r).__module__,
        model=type(m).__name__,
        cases=trials,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    opts = options(
        a.model,
        max_model_len=1152,
        max_num_batched_tokens=576,
        max_num_seqs=2,
        kv_cache_memory_bytes=240 * 2**20,
        gpu_memory_utilization=0.65,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        prefix_match_unit=64,
        limit_mm_per_prompt={"image": 1, "video": 0},
        mm_processor_cache_gb=0.125,
        mm_processor_kwargs=dict(size={"longest_edge": 65536, "shortest_edge": 65536}),
    )
    del opts["block_size"]
    engine = LLM(**opts)
    try:
        collect(engine, a.root)
    finally:
        engine.llm_engine.engine_core.shutdown()
