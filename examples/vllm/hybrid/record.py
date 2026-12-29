"""Trace physical storage, a prompted branch and a forced successor. Run in a new process."""

import argparse
import json
import os
from pathlib import Path

# A single-device in-process investigation, no network or compilation graphs.
os.environ.update(
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_DO_NOT_TRACK="1",
    VLLM_NO_USAGE_STATS="1",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    VLLM_HOST_IP="127.0.0.1",
)
import numpy as np
import torch
from vllm.v1.worker import utils as worker_utils
import vllm
from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.v1.core.kv_cache_utils import get_group_id


def segment(prompt, tail):
    # Deterministic token IDs, not chat text. The first 768 tokens are identical.
    return [101 + i for i in range(prompt)] + [
        1250 + 173 * tail + j for j in range((1, 159, 3, 159)[tail])
    ]


def config(model, junction):
    return dict(
        model=str(model.resolve()),
        language_model_only=True,
        max_model_len=2048,
        max_num_batched_tokens=1536,
        max_num_seqs=2,
        seed=17,
        dtype="bfloat16",
        async_scheduling=False,
        enforce_eager=True,
        enable_chunked_prefill=True,
        kv_cache_memory_bytes=240 * 1024**2,
        gpu_memory_utilization=0.56,
        disable_log_stats=True,
        enable_prefix_caching=True,
        prefix_match_unit=64,
        enable_mamba_shared_prefix_checkpoint=junction,
    )


def tensor_info(x, base):
    return dict(
        shape=list(x.shape),
        stride=list(x.stride()),
        dtype=str(x.dtype),
        offset=x.data_ptr() - base,
        size=x.untyped_storage().nbytes(),
    )


def describe(core, runner, mgr):
    cfg = runner.kv_cache_config
    cc = runner.cache_config
    layers = runner.get_model().language_model.model.layers
    caches = {}
    for i, layer in enumerate(layers):
        if i % 4 == 3:
            caches[i] = [layer.self_attn.attn.kv_cache]
        else:
            caches[i] = list(layer.linear_attn.kv_cache)
    first = caches[0][0].untyped_storage().data_ptr()
    groups = []
    for g, view in zip(cfg.kv_cache_groups, cfg.kv_cache_tensors, strict=True):
        spec = next(iter(g.kv_cache_specs.values()))
        indices = [int(n.split(".layers.")[1].split(".")[0]) for n in view.layers]
        assert all(
            x.untyped_storage().data_ptr() == first for i in indices for x in caches[i]
        )
        groups.append(
            dict(
                layers=indices,
                kind=type(spec).__name__,
                block=g.block_size,
                page_bytes=spec.page_size_bytes,
                total_bytes=view.size,
                layer_stride=view.layer_stride,
                block_stride=view.block_stride,
                offset=view.offset,
                max_blocks=g.max_allocated_blocks_per_request(runner.vllm_config),
                views=[tensor_info(x, first) for x in caches[indices[0]]],
            )
        )
    fields = (
        "hash_block_size",
        "cache_hit_alignment_tokens",
        "mamba_block_size",
        "prefix_cache_retention_interval",
        "kv_cache_size_tokens",
        "kv_cache_max_concurrency",
        "enable_mamba_shared_prefix_checkpoint",
        "kv_cache_memory_bytes",
        "use_replayssm",
    )
    return caches, dict(
        groups=groups,
        lookup=[list(g.group_ids) for g in mgr.coordinator.attention_groups],
        num_blocks=cfg.num_blocks,
        free=mgr.block_pool.get_num_free_blocks(),
        layout=cc.get_resolved_kv_cache_layout().name,
        runner=type(runner).__module__,
        lookahead=mgr.block_pool.num_hash_lookahead_tokens,
        armed=core.scheduler.mamba_shared_prefix_checkpoint,
        backend=[
            type(layers[0].linear_attn).__name__,
            type(layers[3].self_attn.attn.impl).__name__,
        ],
        **{name: getattr(cc, name) for name in fields},
    )


def hook(obj, name, observe):
    original = getattr(obj, name)
    setattr(obj, name, lambda *a, **kw: observe(original, *a, **kw))


class Observation:
    """Sequential probes only. All tensor observations synchronize the device."""

    def __init__(self, engine, path):
        self.engine, self.path = engine, path
        core = engine.engine_core.engine_core
        runner = core.model_executor.driver_worker.model_runner
        self.mgr = core.scheduler.kv_cache_manager
        self.pool = self.mgr.block_pool
        self.caches, layout = describe(core, runner, self.mgr)
        assert layout["layout"] == "LBNHC" and layout["num_blocks"] == 35
        assert (
            layout["lookup"] == [[3], [0, 1, 2]] and layout["mamba_block_size"] == 576
        )
        assert all(
            g["layers"] == list(range(i, 24, 4)) and g["page_bytes"] == 1179648
            for i, g in enumerate(layout["groups"])
        )
        assert layout["groups"][3]["views"][0]["shape"] == [35, 2, 576, 512]
        print("layout", layout)
        self.data = dict(
            vllm=vllm.__version__,
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name(),
            layout=layout,
            requests={},
        )
        hook(worker_utils, "_block_copy_runs", self.copy_runs)
        hook(self.mgr, "get_computed_blocks", self.lookup)
        hook(runner, "prepare_inputs", self.batch)
        hook(runner.model_state, "preprocess_state", self.prepare)
        hook(runner.model_state, "compute_sample_logits", self.logits)

    def copy_runs(self, func, blocks, ids):
        # Observe the actual source, destination and byte ranges before conversion
        # to words. Keep only offsets relative to the slot and the physical page.
        runs = func(blocks, ids)
        base = self.caches[0][0].untyped_storage().data_ptr()
        page = self.data["layout"]["groups"][0]["page_bytes"]
        stride = self.data["layout"]["groups"][0]["layer_stride"]
        slot, start = divmod(blocks.data_ptr() - base, stride)
        assert 0 <= slot < 6 and start < page
        assert blocks.stride(0) * blocks.element_size() == page
        pairs = self.step.setdefault("copy_ids", ids.T.tolist())
        assert pairs == ids.T.tolist()
        src, dst, lengths = runs.reshape(3, len(pairs), -1)
        assert np.all(lengths == lengths[0, 0])
        size = int(lengths[0, 0])
        width = size * lengths.shape[1]
        # In this layout the unsorted runs tile an interval per slot and pair.
        # Different views can cover part of the very same interval.
        assert start + width <= page
        for i, addresses in enumerate([src, dst]):
            origins = base + slot * stride + ids[i] * page
            actual = np.sort(addresses - origins[:, None], axis=1)
            assert np.all(actual == start + np.arange(0, width, size))
        self.step.setdefault("copy_views", []).append(
            dict(
                slot=slot,
                start=start,
                bytes_per_run=size,
                runs_per_pair=lengths.shape[1],
            )
        )
        return runs

    def index(self):
        # Primary keys only. Also inspect all matching hash positions in lookup().
        return [
            [get_group_id(b.block_hash), b.block_hash_num_tokens, b.block_id, b.ref_cnt]
            for b in self.pool.blocks
            if b.block_hash is not None
        ]

    def lookup(self, func, request, *a, **kw):
        blocks, length, boundary = func(request, *a, **kw)
        probes = {}
        for i, h in enumerate(request.block_hashes, 1):
            hits = [self.pool.get_cached_block(h, [g]) for g in range(4)]
            if any(hits):
                probes[i * self.pool.hash_block_size] = [
                    x[0].block_id if x else None for x in hits
                ]
        self.req["lookup"] = dict(
            upper=request.get_max_cache_hit_length(),
            keys=probes,
            hit=length,
            junction=boundary,
            blocks=blocks.get_block_ids(),
        )
        return blocks, length, boundary

    def batch(self, func, decision, *a, **kw):
        batch = func(decision, *a, **kw)
        pos = batch.positions[: batch.num_tokens].tolist()
        assert pos == list(range(pos[0], pos[-1] + 1))
        if pos[0] == self.req["length"]:
            self.step["successor_input"] = batch.input_ids[: batch.num_tokens].tolist()
            assert self.step["successor_input"] == [6602]
        if decision.kv_cache_block_copies:
            assert self.step["copy_ids"] == [
                list(t) for t in decision.kv_cache_block_copies
            ]
        self.step.update(
            span=[pos[0], pos[-1] + 1],
            copies=list(decision.kv_cache_block_copies or []),
            export={
                g: next(iter(p.values()))
                for g, p in (decision.mamba_prefill_checkpoints or {}).items()
            },
            free=self.pool.get_num_free_blocks(),
            tables=[
                list(
                    v.req_to_blocks[batch.req_ids[0]][i].block_id
                    for i in range(len(v.req_to_blocks[batch.req_ids[0]]))
                )
                for v in self.mgr.coordinator.single_type_managers
            ],
        )
        return batch

    def raw(self, block):
        # LBNHC, six layer slots. The byte view covers padding too.
        buf = self.caches[0][0]
        raw = torch.empty(0, dtype=torch.uint8, device=buf.device).set_(
            buf.untyped_storage()
        )
        return raw.view(6, 35, 1179648)[:, block]

    def prepare(self, func, input_batch, block_tables, *a, **kw):
        out = func(input_batch, block_tables, *a, **kw)
        # The manager's table and the gathered GPU row have different owners.
        # Only the two already allocated columns belong to this short continuation.
        if self.damage == "restore":
            assert input_batch.num_reqs == 1
            self.step["device_tables"] = [v[0, :2].tolist() for v in block_tables]
        # The worker has applied any CoW. Model layers have yet to run.
        if self.step["copies"]:
            checks = []
            for src, dst in self.step["copies"]:
                checks.append(bool(torch.equal(self.raw(src), self.raw(dst))))
                self.saved[src, dst] = self.raw(src).clone()
            self.step["equal_before_forward"] = checks
        if self.step["span"] == [768, 771]:
            self.compare_prefix()
        return out

    def compare_prefix(self):
        # All comparisons use the same 768 positions. Ignore padding and later KV.
        table = self.step["tables"]
        assert self.step["equal_before_forward"] == [True] * 4
        assert {row[1] for row in table} == {dst for src, dst in self.step["copies"]}
        if self.uid == "hit":
            self.anchor = {}
        changes = {}
        targets = {}
        with torch.no_grad():
            for i, views in self.caches.items():
                group = i % 4
                if group == 3:
                    key_value = views[0]
                    blocks = table[3]
                    current = [key_value[blocks[0]], key_value[blocks[1], :, :192]]
                else:
                    current = [v[table[group][1]] for v in views]
                if self.uid == "hit":
                    self.anchor[i] = [x.clone() for x in current]
                before = self.anchor[i]
                diff = [
                    int((x != ref).sum())
                    for x, ref in zip(current, before, strict=True)
                ]
                if any(diff):
                    changes[i] = diff
                if group == 3:
                    continue
                if self.damage in ("conv", "state"):
                    current[int(self.damage == "state")].zero_()
                elif self.damage == "restore" and group == 1:
                    for x, ref in zip(current, before, strict=True):
                        x.copy_(ref)
                    targets[i] = table[group][1]
            if self.damage == "restore":
                # Re-read after *all* writes, before the first layer runs.
                self.step["restore_audit"] = dict(
                    layers={
                        i: dict(
                            dst=dst,
                            equals_hit=[
                                torch.equal(view[dst], ref)
                                for view, ref in zip(
                                    self.caches[i], self.anchor[i], strict=True
                                )
                            ],
                        )
                        for i, dst in targets.items()
                    },
                    unchanged={
                        k: torch.equal(self.raw(k), saved)
                        for pair, saved in self.saved.items()
                        for k in pair
                        if k not in targets.values()
                    },
                )
        self.step.update(different_from_hit=changes, intervention=self.damage)

    def logits(self, func, *a, **kw):
        z = func(*a, **kw)
        if z.numel():
            assert z.shape == (1, 248320) and torch.isfinite(z).all()
            key = f"{self.uid}-{len(self.req['steps'])}"
            z.detach().float().cpu().numpy().tofile(self.path / (key + ".f32"))
            self.step.update(raw=key, top=z.argmax().item(), dtype=str(z.dtype))
        return z

    def run(self, uid, ids, damage=None):
        self.uid, self.damage, self.saved = uid, damage, {}
        self.req = self.data["requests"][uid] = dict(length=len(ids), steps=[])
        msg = parse_model_prompt(
            self.engine.vllm_config.model_config, dict(prompt_token_ids=ids)
        )
        (prompt,) = self.engine.renderer.render_cmpl(
            [msg], self.engine.renderer.default_cmpl_tok_params
        )
        self.engine.add_request(
            uid,
            prompt,
            SamplingParams(
                temperature=0,
                ignore_eos=True,
                detokenize=False,
                max_tokens=2,
                allowed_token_ids=[6602],
            ),
        )
        while self.engine.has_unfinished_requests():
            self.step = {}
            reply = self.engine.step()
            self.step["answers"] = [
                [o.num_cached_tokens, list(o.outputs[0].token_ids)] for o in reply
            ]
            if self.saved:
                self.step["unchanged"] = [
                    [bool(torch.equal(self.raw(k), v)) for k in pair]
                    for pair, v in self.saved.items()
                ]
            self.req["steps"].append(self.step)
        self.req.update(index=self.index(), free_after=self.pool.get_num_free_blocks())
        assert self.step["answers"][0][1] == [6602, 6602]
        print(
            uid,
            self.req["lookup"],
            [(x.get("span"), x.get("copies"), x.get("top")) for x in self.req["steps"]],
        )
        (self.path / "events.json").write_text(json.dumps(self.data, indent=2) + "\n")

    def reset(self):
        assert self.engine.reset_prefix_cache()

    def evict(self, name):
        # Remove one of three recurrent checkpoints. Keep the attention page.
        g, n = 1, 768
        (b,) = [k for gid, t, k, ref in self.index() if (gid, t, ref) == (g, n, 0)]
        self.mgr.evict_blocks({b})
        self.data["requests"][name]["evicted"] = b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("mode", choices=["on", "off"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    path = args.root / args.mode
    path.mkdir(exist_ok=False, parents=True)
    assert vllm.__version__ == "0.36.0" and torch.cuda.is_available()
    engine = LLMEngine.from_engine_args(
        EngineArgs(**config(args.model, args.mode == "on"))
    )
    try:
        r = Observation(engine, path)
        a, b, c, d = [segment(768, j) for j in range(4)]
        r.run("A", a)
        r.run("hit", c)
        r.reset()
        r.run("seed", a)
        r.evict("seed")
        r.run("B", b)
        r.run("C", c)
        r.reset()
        r.run("long", d)
        r.run("branch", b)
        r.run("repeat", c)
        if args.mode == "on":
            r.reset()
            r.run("cold", c)
            r.reset()
            r.run("seed_fix", a)
            r.evict("seed_fix")
            r.run("B_fix", b)
            r.run("restored", c, "restore")
            for kind in ("conv", "state"):
                r.reset()
                r.run("seed_" + kind, a)
                r.run(kind, c, kind)
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
