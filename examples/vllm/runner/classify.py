"""Call vLLM 0.36.0 with CPU tensors and synthetic metadata. Does not launch an engine."""

from types import SimpleNamespace as NS
from itertools import accumulate
import json
import numpy as np
import torch
import vllm
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.flashinfer import FlashInferBackend
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.worker.gpu.model_runner import GPUModelRunner, sort_batch_req_ids

assert vllm.__version__ == "0.36.0"


def split(lengths, ordered):
    q = [lengths[i] for i in ordered]
    offsets = torch.tensor(list(accumulate(q, initial=0)), dtype=torch.int32)
    seq = torch.tensor(q, dtype=torch.int32) + 16
    meta = CommonAttentionMetadata(
        query_start_loc=offsets,
        query_start_loc_cpu=offsets,
        seq_lens=seq,
        seq_lens_cpu_upper_bound=seq,
        max_seq_len=16 + max(q),
        num_reqs=len(q),
        num_actual_tokens=sum(q),
        max_query_len=max(q),
        block_table_tensor=torch.zeros(len(q), 2, dtype=torch.int32),
        slot_mapping=torch.arange(sum(q)),
    )
    return split_decodes_and_prefills(meta, decode_threshold=2, require_uniform=True)


def graph(start, prefill, n):
    # Only the fields read by the release's specific pre-dispatch gather.
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.decode_query_len = n
    runner.adaptive_verification = runner.pcp_manager = None
    runner.use_pp = False
    runner.req_states = NS(
        req_id_to_index={"R": 0},
        prefill_len=NS(np=np.array([prefill])),
        num_computed_prefill_tokens=np.array([min(start, prefill)]),
    )
    decision = NS(
        num_scheduled_tokens={"R": n},
        total_num_scheduled_tokens=n,
        scheduled_spec_decode_tokens={},
    )
    batch, count = runner.gather_batch_req_state(decision, False)
    return dict(
        start=start,
        prefill=prefill,
        n=n,
        prompt=bool(batch.is_prefilling_np[0]),
        eligible=batch.decode_graph_eligible,
        uniform=count,
    )


def main():
    for num in [1, 8]:
        lengths = {"T": 1, **{f"D{i}": 2 for i in range(num)}}
        drafts = {key: [41] for key in lengths if key != "T"}
        for mode, ids in [
            ("release", sort_batch_req_ids(lengths, drafts, 2)),
            ("ascending", sorted(lengths, key=lengths.get)),
        ]:
            print(json.dumps(dict(mode=mode, ids=ids, split=split(lengths, ids))))
    for case in [(0, 1, 1), (16, 17, 1), (16, 16, 1), (16, 18, 2), (16, 16, 2)]:
        print(json.dumps(graph(*case)))
    for d in [96, 128, 130]:
        print(
            json.dumps(
                dict(
                    d=d,
                    fa=FlashAttentionBackend.supports_head_size(d),
                    fi=FlashInferBackend.supports_head_size(d),
                )
            )
        )


if __name__ == "__main__":
    main()
