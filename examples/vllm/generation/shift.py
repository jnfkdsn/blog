"""Replay actual target rows through two vLLM 0.36 draft input kernels, without loading drafters."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
import vllm
from vllm.v1.worker.gpu.spec_decode.standalone_ar import speculator as standalone
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as dependent


def gpu(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def prepare(d, shift):
    n = len(d["names"])
    size = len(d["ids"])
    cap = max(d["slots"]) + 1
    seq = [d["positions"][end - 1] + 1 for end in d["starts"][1:]]
    source = NS(
        num_reqs=n,
        num_tokens=size,
        query_start_loc_np=np.array(d["starts"], np.int32),
        query_start_loc=gpu(d["starts"]),
        seq_lens=gpu(seq),
        input_ids=gpu(d["ids"]),
        positions=gpu(d["positions"]).long(),
        idx_mapping=gpu(d["slots"]),
    )

    def blank(length):
        return torch.full((length,), -7, dtype=torch.int32, device="cuda")

    out = NS(
        query_start_loc=blank(n + 1),
        seq_lens=blank(n),
        input_ids=blank(size + n),
        positions=blank(size + n).long(),
    )
    last = blank(cap).long()
    last[source.idx_mapping.long()] = gpu(d["last"]).long()
    final = blank(n)
    rejected = gpu(d["rejected"])
    if shift:
        dependent.prepare_prefill_inputs(
            final, blank(1), out, source, gpu(d["valid"]), rejected, last, blank(cap), n
        )
        length = size
    else:
        length = standalone.prepare_prefill_inputs(
            out, source, last, rejected, out.input_ids, out.positions, final, n, 192
        )
    return dict(
        starts=out.query_start_loc.tolist(),
        ids=out.input_ids[:length].tolist(),
        positions=out.positions[:length].tolist(),
        seq_lens=out.seq_lens.tolist(),
        final=final.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/generation",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs/generation",
    )
    a = parser.parse_args()
    assert torch.cuda.is_available() and vllm.__version__ == "0.36.0"
    data = {}
    for case in ("async", "cities"):
        d = json.loads((a.root / (case + ".json")).read_text())["steps"][1]["device"]
        data[case] = dict(standalone=prepare(d, False), dependent=prepare(d, True))
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out / "shift.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
