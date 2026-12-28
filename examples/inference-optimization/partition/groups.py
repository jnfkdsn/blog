"""Run vLLM 0.11.2's reorder and split helpers on CPU; no model forward."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import vllm
from vllm.v1.attention.backends.utils import (
    reorder_batch_to_split_decodes_and_prefills,
    split_decodes_and_prefills,
)


def case(ptr, *, violate_order=False):
    lengths = [b-a for a, b in zip(ptr, ptr[1:])]
    assert min(lengths) > 0
    # Threshold 1: all singletons must precede all longer queries.
    ordered = lengths[:lengths.count(1)] == [1] * lengths.count(1)
    assert ordered != violate_order
    m = SimpleNamespace(query_start_loc_cpu=torch.tensor(ptr, dtype=torch.int32),
                        num_reqs=len(lengths), num_actual_tokens=ptr[-1],
                        max_query_len=max(lengths))
    nd, npref, td, tp = split_decodes_and_prefills(m, decode_threshold=1, require_uniform=True)
    if ordered:
        assert nd == lengths.count(1) and td == nd
    rel = [v-ptr[nd] for v in ptr[nd:]] if npref else []
    print(ptr, (nd, npref, td, tp), rel)
    return dict(ptr=ptr, split=[nd, npref, td, tp], prefill_local=rel)


class Requests:
    """Only the fields the reorder helper reads. No GPU buffers or page allocator."""
    def __init__(self, turn):
        self.req_ids = list(turn["names"])
        self.num_computed_tokens_cpu = np.array([turn["pos"][i] for i in turn["layout"][0][:-1]])
        self.swaps = []

    def swap_states(self, i, j):
        self.swaps.append([i, j])
        self.req_ids[i], self.req_ids[j] = self.req_ids[j], self.req_ids[i]
        prev = self.num_computed_tokens_cpu
        prev[[i, j]] = prev[[j, i]]


def second_turn():
    record = Path(__file__).resolve().parents[1] / "results/model.json"
    model = json.loads(record.read_text())
    turn = model["schedule"]["turns"][1]
    ptr = turn["layout"][0]
    batch = Requests(turn)
    counts = dict(zip(batch.req_ids, np.diff(ptr).tolist(), strict=True))
    misplaced = case(ptr, violate_order=True)  # Deliberately skip reordering once.
    assert misplaced["split"] == [0, 2, 0, 4]
    scheduler = SimpleNamespace(num_scheduled_tokens=counts)
    changed = reorder_batch_to_split_decodes_and_prefills(batch, scheduler, decode_threshold=1)
    assert changed
    grouped = [0]
    for name in batch.req_ids:
        grouped.append(grouped[-1] + counts[name])
    reversed_turn = model["controls"]["reverse_turn"]
    assert "".join(batch.req_ids) == reversed_turn["names"]
    assert grouped == reversed_turn["layout"][0]
    return dict(before=turn["names"], skipped_reorder=misplaced, swaps=batch.swaps,
                after="".join(batch.req_ids), grouped=case(grouped))


if __name__ == "__main__":
    folder = Path(os.environ.get("RUN_DIR", "runs/partition"))
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(vllm=vllm.__version__, torch=torch.__version__,
                  data=[case(p) for p in [[0,1,2,3,4], [0,1,4], [0,2,4]]],
                  second_turn=second_turn())
    with (folder / "groups.json").open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
