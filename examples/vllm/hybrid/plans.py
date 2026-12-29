"""Exercise the equal-page planner with different counts of full and windowed layers."""

from pathlib import Path
import json
import sys
from lookup import torch, vllm, AttentionSpec, FullAttentionManager, SlidingWindowManager
from vllm.v1.core.kv_cache_planning import (
    _get_kv_cache_groups_uniform_page_size,
    _get_kv_cache_bytes_per_block,
    KVCacheLayout,
)


def plan(counts):
    spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    configs = [
        FullAttentionManager.layer_config(spec),
        SlidingWindowManager.layer_config(spec, sliding_window=64),
    ]
    layers = {
        f"{tag}{i}": cfg
        for tag, cfg, n in zip("FW", configs, counts, strict=True)
        for i in range(n)
    }
    groups = _get_kv_cache_groups_uniform_page_size(layers)
    block = _get_kv_cache_bytes_per_block(groups, KVCacheLayout.LBNHC)
    width = block // spec.page_size_bytes
    assert width == max(len(g.kv_cache_specs) for g in groups)
    return dict(
        counts=counts,
        groups=[list(g.kv_cache_specs) for g in groups],
        page=spec.page_size_bytes,
        block=block,
        slots=width,
        padding=len(groups) * width - sum(counts),
    )


if __name__ == "__main__":
    assert vllm.__version__ == "0.36.0"
    spans = [plan(counts) for counts in [(6, 18), (6, 8), (6, 9), (6, 10), (6, 12), (6, 20)]]
    print(spans)
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    (root / "plans.json").write_text(json.dumps(spans, indent=2) + "\n")
