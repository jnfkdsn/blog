"""Controlled vLLM 0.36 GPU kernels. No model, profiling or distributed launch."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
import vllm
from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample


def lottery(q, p):
    # Stratify the proposals exactly in proportion to q. Only the rejection
    # decision and new sample come from the vLLM kernel.
    n, width = 16384, 128
    device = "cuda"
    ip = torch.arange(n, device=device, dtype=torch.int32)
    slots = ip.flip(0)
    ids = torch.stack(
        (ip * 0, (ip % 8 >= 4).int() + (ip % 8 >= 6).int() if q else ip * 0), 1
    )
    pos = torch.tensor([13, 14], device=device).repeat(n)
    cache = None
    if q:
        cache = DraftLogitsCache(
            n, 1, width, dtype=torch.float32, fill=-torch.inf, device=device
        )
        cache.values[:, :, 0:3] = torch.tensor(q, device=device).log()
    z = torch.full((n, 2, width), -torch.inf, device=device)
    z[:, 0, :3] = torch.tensor(p, device=device).log()
    z[:, 1, 3] = 0  # the bonus is always 3
    y, length = rejection_sample(
        z.view(-1, width),
        cache,
        ids.flatten(),
        torch.arange(n + 1, device=device, dtype=torch.int32) * 2,
        pos,
        slots,
        slots.repeat_interleave(2),
        (pos - 13).int(),
        torch.ones(n, device=device),
        ip.long() + 100000,
        1,
    )
    keep = length == 2
    assert ((length == 1) | keep).all() and (y[keep, 1] == 3).all()
    assert (y[keep, 0] == ids[keep, 1]).all()
    assert ((y[:, 0] >= 0) & (y[:, 0] < 3)).all()
    mat = torch.bincount((ids[:, 1] * 3 + y[:, 0]).long(), minlength=9).reshape(3, 3)
    return dict(
        p=p,
        q=q or [1, 0, 0],
        cached=cache is not None,
        trials=n,
        kept=int(keep.sum()),
        draft_by_output=mat.tolist(),
    )


def select_and_assign(mid_cost, prob):
    # B and A each have one non-draft token and two proposed drafts.
    # Host estimates the total using old confidences. A's newer confidence is prob.
    slots = np.array([3, 1], np.int32)
    stale = np.zeros((5, 2), np.float32)
    stale[3], stale[1] = [7 / 8, 3 / 4], [3 / 4, 1 / 2]
    scheduled = np.array([3, 3], np.int32)
    drafts = np.array([2, 2], np.int32)
    manager = NS(
        cost_tables=av.build_cost_tables_from_curves(
            [(1, 0.5), (2, 0.5)], [(2, 1.5), (4, mid_cost - 0.5), (6, 4.5)], 2, 6, 6
        ),
        _stale_confidences=[NS(np=stale)],
        _stale_idx=0,
        num_speculative_steps=2,
        _max_total_logits=6,
        num_bonus_tokens=1,
        req_states=NS(
            num_computed_tokens_np=np.full(5, 9), prefill_len=NS(np=np.full(5, 10))
        ),
    )
    group = NS(broadcast_object=lambda value, src: value)
    with patch.object(av, "get_tp_group", return_value=group):
        total = av.AdaptiveVerificationManager.get_num_tokens(
            manager, scheduled, drafts, slots
        )
    _, mandatory, extra = manager._batch_budget
    assert total == 2 + extra
    current = stale.copy()
    current[1, 0] = prob
    cap = torch.as_tensor(drafts, device="cuda")
    if extra == 0:
        cap.zero_()
    elif extra < drafts.sum():
        av.assign_draft_token_budget(
            torch.as_tensor(current, device="cuda"),
            torch.as_tensor(slots, device="cuda"),
            cap,
            extra,
            torch.empty(4, dtype=torch.int32, device="cuda"),
        )
    rows = (cap.cpu().numpy() + mandatory).tolist()
    return dict(
        cost4=mid_cost,
        current_a=prob,
        cost_curve=(manager.cost_tables[0][2] + manager.cost_tables[1][2:7]).tolist(),
        extra=extra,
        total=total,
        rows=rows,
    )


def delayed_budget(depth):
    # One persistent request at slot 1, then replace it after a full turn.
    state = NS(
        max_num_reqs=2,
        num_speculative_steps=2,
        device=torch.device("cuda:0"),
        num_computed_tokens_np=np.array([0, 9]),
        prefill_len=NS(np=np.array([0, 10])),
    )
    manager = av.AdaptiveVerificationManager(
        state,
        torch.zeros(3, device=state.device, dtype=torch.int32),
        num_bonus_tokens=1,
        max_total_logits=3,
        max_concurrent_batches=depth,
    )
    # For 1/2/3 rows the synthetic total costs are 1/1.5/2.
    manager.cost_tables = (np.zeros(2), np.array([0, 1, 1.5, 2]))
    b = NS(num_reqs=1, idx_mapping=torch.tensor([1], device=state.device))
    slots = np.array([1], np.int32)
    trace = []
    group = NS(broadcast_object=lambda value, src: value)
    manager.add_request(1)
    for step, c in enumerate((1 / 8, 3 / 4, 1 / 4, 7 / 8, 1 / 2, 3 / 8, 5 / 8, 1 / 8)):
        if step == 5:
            manager.add_request(1)
        i = manager._stale_idx
        before = manager._stale_confidences[i].np[1].tolist()
        with patch.object(av, "get_tp_group", return_value=group):
            rows = manager.get_num_tokens(np.array([3]), np.array([2]), slots)
        # Capture the ranking input before proposing. No CPU read of an in-flight copy.
        device = manager._confidence_probs[1].clone()
        manager.record_confidences(torch.tensor([[c, c]], device=state.device), b)
        trace.append(dict(slot=i, cpu=before, rows=rows, gpu=device, new=c))
    for t in trace:
        t["gpu"] = t["gpu"].tolist()
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs/generation",
    )
    a = parser.parse_args()
    assert vllm.__version__ == "0.36.0" and torch.cuda.is_available()
    a.out.mkdir(exist_ok=True, parents=True)
    q = [0.5, 0.25, 0.25]
    p = [0.25, 0.375, 0.375]
    data = dict(
        version=vllm.__version__,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        budget=[select_and_assign(c, s) for c, s in ((3, 0.75), (3, 0.25), (4, 0.75))],
        samples=[
            lottery(q, p),
            lottery(None, p),
            lottery(q, [0, 0.5, 0.5]),
            lottery(q, [0.25, 0.25, 0.5]),
        ],
        buffers={str(depth): delayed_budget(depth) for depth in (2, 3)},
    )
    with (a.out / "kernels.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
