"""Use vLLM's own group policies, index, pool and coordinator. No device tensors."""

from pathlib import Path
import json
import sys

import torch
import vllm
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash, get_request_block_hasher
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, KVCacheConfig, MambaSpec
from vllm.v1.request import Request

from grid import points, count, present

SIZE = 4


def pool(n):
    spec = AttentionSpec(block_size=SIZE, num_kv_heads=1, head_size=2, dtype=torch.float32)
    state = MambaSpec(block_size=SIZE, shapes=((4, 4),), dtypes=(torch.float32,))
    groups = [
        FullAttentionManager.layer_config(spec),
        SlidingWindowManager.layer_config(spec, sliding_window=6),
        MambaManager.layer_config(
            state, enable_prefix_caching=True, num_speculative_blocks=0
        ),
    ]
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({key: item}) for key, item in zip("FSM", groups)
        ],
    )
    mgr = KVCacheManager(
        config,
        max_model_len=64,
        scheduler_block_size=SIZE,
        hash_block_size=SIZE,
        enable_caching=True,
    )
    ids = list(range(1, n * SIZE + 2))
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, eos_token_id=100)
    req = Request(
        request_id="lookup",
        prompt_token_ids=ids,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(SIZE, sha256),
    )
    blocks = [mgr.block_pool.get_new_blocks(n) for _ in groups]
    return mgr, req, blocks


def install(mgr, req, blocks, masks):
    # A leading hole is possible after eviction. Other blocks keep their keys.
    bp = mgr.block_pool
    for g, row in enumerate(blocks):
        for j, b in enumerate(row, 1):
            on = present(masks[g], j)
            if on and b.block_hash is None:
                bp.cache_partial_block(req, b, j * SIZE, g, SIZE)
            if not on and b.block_hash is not None:
                bp.evict_blocks({b.block_id})
            assert on == (b.block_hash is not None)
    bp.new_step_starts()  # Simulate completed writes. No worker in this experiment.


def example():
    masks = (31, 27, 10)
    mgr, req, blocks = pool(5)
    install(mgr, req, blocks, masks)
    calls = []
    original = {
        cls: cls.__dict__["find_longest_cache_hit"]
        for cls in (FullAttentionManager, SlidingWindowManager, MambaManager)
    }
    for group in mgr.coordinator.attention_groups:
        cls = group.manager_cls

        def observe(*, fn=cls.find_longest_cache_hit, **kw):
            answer = fn(**kw)
            calls.append([kw["kv_cache_group_ids"][0], kw["max_length"], answer[1]])
            return answer

        cls.find_longest_cache_hit = staticmethod(observe)
    # Use this process only for the experiment. Remove all hooks before the sweep.
    try:
        rows, hit, boundary = mgr.get_computed_blocks(req)
    finally:
        for group in mgr.coordinator.attention_groups:
            group.manager_cls.find_longest_cache_hit = original[group.manager_cls]
    assert hit == 8 and boundary == 20
    return dict(
        masks=masks,
        sets=[sorted(s) for s in points(masks, 5)],
        calls=calls,
        groups=rows.get_block_ids(),
        hit=hit,
        boundary=boundary,
    )


def sweep():
    mgr, req, blocks = pool(4)

    def check(masks, limit, expected):
        if limit == 0:
            install(mgr, req, blocks, masks)
        rows, hit, _ = mgr.get_computed_blocks(req, max_cache_hit_length=limit * SIZE)
        assert hit == expected * SIZE, (masks, limit, expected, hit)
        for group, need in enumerate((expected, min(expected, 2), min(expected, 1))):
            row = rows.blocks[group]
            assert len(row) == expected
            for i, b in enumerate(row):
                assert b is (
                    blocks[group][i] if i >= expected - need else mgr.block_pool.null_block
                )

    return count(check)


if __name__ == "__main__":
    assert vllm.__version__ == "0.36.0"
    init_none_hash(sha256)
    record = {"example": example(), "sweep": sweep()}
    print(record)
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    (root / "lookup.json").write_text(json.dumps(record, indent=2) + "\n")
