"""Optional GPU lab. Random matrices of Qwen3-1.7B shape, no model weights."""

import argparse
import json
import torch
from torch.nn import functional as F

B, D, V = 4, 2048, 151936


def project(x, w, keep, how):
    if how == "all":
        return F.linear(x, w)
    if how == "slice":
        return F.linear(x, w).index_select(0, keep)
    if how == "select":
        return F.linear(x.index_select(0, keep), w)
    raise ValueError(how)


@torch.no_grad()
def measure(lengths):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("requires a BF16 CUDA device")
    torch.manual_seed(17)
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                batch=B,
                hidden=D,
                vocab=V,
                dtype="bfloat16",
            )
        )
    )
    options = dict(dtype=torch.bfloat16, device="cuda")
    w = torch.randn(V, D, **options)
    w.mul_(D**-0.5)
    for length in lengths:
        x = torch.randn(B * length, D, **options)
        keep = torch.arange(length - 1, B * length, length, device="cuda")
        for how in ("all", "slice", "select"):
            project(x, w, keep, how)
        # Bring only validation rows to the CPU, outside the allocation sample.
        reference = None
        for how in ("all", "slice", "select"):
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            y = project(x, w, keep, how)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - base
            live = torch.cuda.memory_allocated() - base
            rows = (y[keep] if how == "all" else y).float().cpu()
            if reference is None:
                reference = rows
            torch.testing.assert_close(rows, reference, atol=0.04, rtol=0.01)
            print(
                json.dumps(
                    dict(
                        length=length,
                        mode=how,
                        shape=list(y.shape),
                        live_bytes=live,
                        peak_bytes=peak,
                        max_abs=float((rows - reference).abs().max()),
                    )
                )
            )
            del y
        del x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 1024])
    args = parser.parse_args()
    if not all(1 <= n <= 1024 for n in args.lengths):
        parser.error("short probes only, choose lengths 1..1024")
    measure(args.lengths)
