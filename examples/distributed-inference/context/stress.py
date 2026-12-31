"""Equal-score shift test for vLLM 0.36.0. One GPU, no process group or model."""

from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
import json

import torch
from device import dcp

OFFSETS = [0, 1024, 65536, 2**20, 2**22, 2**23, 2**24]
# Each pair occupies one output component, repeated to fill a 128-wide head.
PAIRS = [(1.0, 1.0), (1.0, 3.0), (1.0, -1.0), (1.0, -0.999)]


@torch.no_grad()
def run(dtype):
    batch, heads, width = len(OFFSETS), 8, 128
    slots = 4 // torch.empty((), dtype=dtype).element_size()
    local = torch.tensor(PAIRS, dtype=torch.float64).T.to(dtype)
    # Normalize the actual stored inputs. This removes input casting as a confounder.
    reference = local.double().mean(0)
    lse = torch.tensor(OFFSETS, device="cuda", dtype=torch.float32)
    lse = lse[:, None].expand(batch, heads).contiguous()
    send = []
    for values in local:
        v = (
            values.cuda()
            .repeat(width // len(PAIRS))
            .expand(batch, heads, width)
            .contiguous()
        )
        buf = torch.empty(
            (2, batch, heads // 2, width + slots), device="cuda", dtype=dtype
        )
        dcp._dcp_a2a_pack_send(
            v,
            lse,
            buf,
            None,
            None,
            has_mask=False,
            world_size=2,
            h_per_rank=heads // 2,
            head_dim=width,
            lse_pack_dim=slots,
        )
        send.append(buf)
    result, logs = [], []
    for recv in torch.stack(send).transpose(0, 1).contiguous():
        out = torch.empty((batch, heads // 2, width), device="cuda", dtype=dtype)
        log = torch.empty_like(out[:, :, 0], dtype=torch.float32)
        dcp._dcp_a2a_unpack_combine(
            recv,
            out,
            log,
            head_dim=width,
            lse_pack_dim=slots,
            return_lse=True,
            is_lse_base_on_e=True,
        )
        result.append(out)
        logs.append(log)
    full = torch.cat(result, dim=1).cpu().double()
    lses = torch.cat(logs, dim=1).cpu().double()
    y = full[:, 0, : len(PAIRS)]
    assert torch.equal(full, y[:, None, :].repeat(1, heads, width // len(PAIRS)))
    assert torch.equal(lses, lses[:, :1].expand_as(lses))
    assert torch.equal(y[0], reference)
    assert torch.isfinite(y).all() and torch.isfinite(lses).all()
    return dict(
        dtype=str(dtype),
        slots=slots,
        inputs=local.T.double().tolist(),
        relative=reference.tolist(),
        global_lse=lses[:, 0].tolist(),
        outputs=y.tolist(),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=False)
    record = dict(
        device=torch.cuda.get_device_name(),
        vllm=version("vllm"),
        torch=str(torch.__version__),
        triton=version("triton"),
        offsets=OFFSETS,
        pairs=PAIRS,
        cases=[],
    )
    for kind in (torch.float32, torch.float16, torch.bfloat16):
        case = run(kind)
        record["cases"].append(case)
        print(kind, case["outputs"], flush=True)
    (root / "stress.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
