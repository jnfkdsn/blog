"""A hit is a length. Preparing an input also needs a usable copy source."""

from pathlib import Path
import json
import sys

from lookup import (
    torch,
    vllm,
    sha256,
    init_none_hash,
    SamplingParams,
    Request,
    get_request_block_hasher,
    FullAttentionManager,
    MambaManager,
    KVCacheGroup,
    KVCacheConfig,
    KVCacheManager,
    AttentionSpec,
    MambaSpec,
)


def prepare(alternate, delayed_state=False):
    full = FullAttentionManager.layer_config(
        AttentionSpec(block_size=8, num_kv_heads=1, head_size=1, dtype=torch.float32)
    )
    state = MambaManager.layer_config(
        MambaSpec(block_size=8, shapes=((4, 4),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=0,
    )
    groups = [
        KVCacheGroup.from_layers({"full": full}),
        KVCacheGroup.from_layers({"state": state}),
    ]
    mgr = KVCacheManager(
        KVCacheConfig(num_blocks=24, kv_cache_tensors=[], kv_cache_groups=groups),
        max_model_len=64,
        scheduler_block_size=8,
        hash_block_size=2,
    )
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, eos_token_id=100)
    req = Request(
        request_id="consumer",
        prompt_token_ids=list(range(1, 10)),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(2, sha256),
    )
    bp = mgr.block_pool
    early, exact, whole = bp.get_new_blocks(3)
    if alternate:
        bp.cache_partial_block(req, early, 6, 0, 8)
    if not delayed_state:
        bp.cache_partial_block(req, exact, 6, 1, 8)
    mgr.new_step_starts()
    bp.cache_partial_block(req, whole, 8, 0, 8)
    if delayed_state:
        bp.cache_partial_block(req, exact, 6, 1, 8)
    return mgr, req, (early, exact, whole)


def bounded():
    # Same nine inputs. No new request is scheduled between lookups.
    mgr, req, (early, _, _) = prepare(False)
    mgr.new_step_starts()

    def query(limit):
        pages, hit, _ = mgr.get_computed_blocks(req, max_cache_hit_length=limit)
        return dict(limit=limit, hit=hit, selected=pages.get_block_ids())

    rows = [query(8), query(6)]
    mgr.block_pool.cache_partial_block(req, early, 6, 0, 8)
    mgr.new_step_starts()
    rows.append(query(6))
    assert [r["hit"] for r in rows] == [6, 0, 6]
    assert [r["selected"] for r in rows] == [([3], [2]), ([], []), ([1], [2])]
    return rows


def trial(alternate, delayed_state=False):
    mgr, req, (early, exact, whole) = prepare(alternate, delayed_state)
    bp = mgr.block_pool
    blocks, hit, boundary = mgr.get_computed_blocks(req)
    assert (hit, boundary) == (6, 8)
    assert blocks.blocks[0][0] is (early if alternate else whole)
    assert blocks.blocks[1][0] is exact
    result = dict(
        older_tail=alternate,
        new_state=delayed_state,
        hit=hit,
        junction=boundary,
        selected=blocks.get_block_ids(),
        ready=[not bp.is_block_unmaterialized(row[0]) for row in blocks.blocks],
    )
    free = bp.get_num_free_blocks()

    def attempt():
        return mgr.allocate_slots(req, 3, hit, blocks, has_scheduled_reqs=False) is not None

    result["now"] = attempt()
    assert result["now"] == (alternate and not delayed_state)
    if not result["now"]:
        assert bp.get_num_free_blocks() == free
        mgr.new_step_starts()
        assert attempt()
    copies, held = mgr.take_kv_cache_block_copies()
    assert set(c.src_block_id for c in copies) == {row[0].block_id for row in blocks.blocks}
    result["copies"] = list(copies)
    bp.free_blocks(held)
    mgr.free(req)
    return result


if __name__ == "__main__":
    assert vllm.__version__ == "0.36.0"
    init_none_hash(sha256)
    rows = [trial(True), trial(False), trial(True, True)]
    data = dict(trials=rows, bounds=bounded())
    print(data)
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    (root / "partial.json").write_text(json.dumps(data, indent=2) + "\n")
