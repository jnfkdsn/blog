"""Run the two fixed vLLM DCP kernels locally; emulate ONLY the redistribution by transposition."""

import json
import math
from pathlib import Path
from argparse import ArgumentParser
from importlib.metadata import version
import torch as t

if version("vllm").split("+")[0] != "0.36.0":
    raise RuntimeError("private kernel API: use vLLM 0.36.0")
from vllm.v1.attention.ops import dcp
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens, cp_local_slot
from vllm.triton_utils import triton, tl


@triton.jit
def slots_kernel(table, out, rank, stripe: tl.constexpr):
    pos = tl.arange(0, 32)
    number = tl.load(table + pos // 8)
    addr = cp_local_slot(pos, number, 4, 4, rank, 2, stripe, -1)
    tl.store(out + pos, addr)


def addresses():
    sizes = [0, 1, 4, 5, 8, 27, 28, 29, 30, 32]
    sizes_device = t.tensor(sizes, dtype=t.int32, device="cuda")
    results = []
    for stripe in (1, 2, 4):
        for r, table in enumerate(([2, 0, 3, 1], [1, 3, 0, 2])):
            view = prepare_dcp_local_seq_lens(
                t.full((128,), -11, dtype=t.int32, device="cuda"),
                sizes_device,
                len(sizes),
                2,
                r,
                stripe,
                num_reqs_padded=12,
            )
            counts = view.tolist()
            owner = [p for p in range(32) if p // stripe % 2 == r]
            assert counts == [sum(p < n for p in owner) for n in sizes] + [0, 0]
            out = t.empty(32, dtype=t.int32, device="cuda")
            slots_kernel[(1,)](
                t.tensor(table, dtype=t.int32, device="cuda"), out, r, stripe
            )
            expected = [-1] * 32
            for k, p in enumerate(owner):
                expected[p] = 4 * table[k // 4] + k % 4
            assert out.tolist() == expected
            results.append(
                dict(stripe=stripe, rank=r, lengths=counts, slots=out.tolist())
            )
    return dict(inputs=sizes, tests=results)


@t.no_grad()
def check():
    t.manual_seed(49)
    n, h, k, width = 2, 8, 13, 128
    B = 4
    valid = [13, 1, 7, 0]
    L = t.tensor(valid)
    q = t.randn(B, h, width, dtype=t.float64)
    K, V = t.randn(2, B, h, k, width, dtype=t.float64).unbind(0)
    scores = t.einsum("bhd,bhkd->bhk", q, K) / math.sqrt(width)
    scores.masked_fill_(t.arange(k)[None, None, :] >= L[:, None, None], -math.inf)
    target = t.einsum("bhk,bhkd->bhd", scores.softmax(-1), V)[:3]
    logRef = t.logsumexp(scores, -1)[:3]
    slots = t.arange(
        4, dtype=t.int32, device="cuda"
    )  # three real rows, one padding row
    sn = []
    for i in range(n):
        lengths = ((L[:3] + n - i - 1) // n).to(device="cuda", dtype=t.int32)
        partial = scores[:, :, i::n]
        values = t.einsum("bhk,bhkd->bhd", partial.softmax(-1), V[:, :, i::n])
        logw = partial.logsumexp(-1)
        # Force a bad local sentinel: mask must override it for empty shards and padding.
        values[logw == -math.inf] = 13
        logw[logw == -math.inf] = 99
        sn.append((values.bfloat16().cuda(), logw.float().cuda(), lengths))
    stats = []
    for mask, log2, base_e in [
        (True, False, True),
        (True, True, False),
        (True, True, True),
        (False, False, True),
    ]:
        buf = []
        for values, score, lens in sn:
            send = t.full(
                (n, B, h // n, width + 2), -19.0, device="cuda", dtype=t.bfloat16
            )
            dcp._dcp_a2a_pack_send(
                values,
                score / math.log(2) if log2 else score,
                send,
                lens if mask else None,
                slots if mask else None,
                has_mask=mask,
                world_size=n,
                h_per_rank=h // n,
                head_dim=width,
                lse_pack_dim=2,
            )
            buf.append(send)
        # S[source,dest,...] -> R[dest,source,...] locally, without a process group.
        recv = t.stack(buf).transpose(0, 1).contiguous()
        outputs = []
        lses = []
        for block in recv:
            out = t.empty((B, h // n, width), device="cuda", dtype=t.bfloat16)
            lse = t.empty((B, h // n), device="cuda", dtype=t.float32)
            dcp._dcp_a2a_unpack_combine(
                block,
                out,
                lse,
                head_dim=width,
                lse_pack_dim=2,
                return_lse=True,
                is_lse_base_on_e=base_e,
            )
            outputs.append(out)
            lses.append(lse)
        y = t.cat(outputs, dim=1).cpu().double()
        z = t.cat(lses, dim=1).cpu().double()
        if not base_e:
            z = z * math.log(2)
        per = (y[:3] - target).abs().flatten(1).amax(-1).tolist()
        row = dict(
            mask=mask,
            input_log2=log2,
            kernel_base_e=base_e,
            max_by_row=per,
            max_lse_error_vs_natural=float((z[:3] - logRef).abs().max()),
            pad_zero=bool((y[-1] == 0).all()),
            pad_neg_inf=bool(t.isneginf(z[-1]).all()),
        )
        print(row, flush=True)
        stats.append(row)
    for good in stats[:2]:
        assert (
            max(good["max_by_row"]) < 0.03 and good["max_lse_error_vs_natural"] < 1e-5
        )
        assert good["pad_zero"] and good["pad_neg_inf"]
    assert max(stats[2]["max_by_row"]) > 0.04 and stats[3]["max_by_row"][1] > 1
    return stats


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    root = p.parse_args().out
    root.mkdir(parents=True, exist_ok=False)
    tests = addresses()
    check()
    t.cuda.synchronize()
    before = t.cuda.memory_allocated()
    t.cuda.reset_peak_memory_stats()
    cases = check()
    t.cuda.synchronize()
    measured = t.cuda.max_memory_allocated() - before
    info = dict(
        device=t.cuda.get_device_name(),
        torch=str(t.__version__),
        vllm=version("vllm"),
        process_peak_delta=measured,
        placement=tests,
        merge=cases,
    )
    (root / "device.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
