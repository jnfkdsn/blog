"""Freeze the first five outputs. Vary the co-scheduled prompt on turn six."""

import argparse
import json
from pathlib import Path

import flashinfer
import torch
from bench import inputs
from engine.device_pages import Store, append
from measure import load
from observe import records, reconstruct
from serve import workspace

ROOT = Path(__file__).parent


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", type=Path, default=ROOT / "results/interrupt.txt")
    args = p.parse_args()
    model, tokens, info = load(args.folder)
    work = workspace(600)
    info.update(flashinfer=flashinfer.__version__)
    runs = []
    for _, cases, trace, metadata in records(args.record):
        data = reconstruct(cases, trace, metadata)
        assert tokens == metadata["tokens"] and info["revision"] == metadata["revision"]
        runs.append(data["outputs"])
    prefixes = [runs[0][n][:5] for n in ("0", "1")]
    assert all([out[n][:5] for n in ("0", "1")] == prefixes for out in runs)
    jobs = inputs(tokens, [[0, 128, 32], [0, 128, 32], [180, 2048, 4]])
    short = [jobs[str(i)]["ids"] + prefixes[i] for i in range(2)]
    ref = (
        model(torch.tensor([short[0]], device="cuda"), use_cache=False)
        .logits[0, -1]
        .float()
    )
    pr = ref.softmax(-1)
    ids = sorted({out["0"][5] for out in runs})

    def row(y):
        return dict(
            winner=int(y.argmax()),
            scores=y[ids].tolist(),
            tv=float((y.softmax(-1) - pr).abs().sum() / 2),
        )

    probes = []
    for q in [0, 128, 512, 2048]:
        store = Store(model, range(600))
        names = ["0", "1"]
        for name in names:
            store.pool.open(name)
        # Restore identical logical and physical histories, all with the
        # same batch shape. Supply the fixed output from the trace each time.
        for end in range(128, 133):
            append(
                model, store, work, names, [s[:end] for s in short], projection="none"
            )
        seq = short
        if q:
            store.pool.open("2")
            names = names + ["2"]
            seq = short + [jobs["2"]["ids"][:q]]
        # Hold the vocabulary projection size fixed, including q=2048.
        logits = append(model, store, work, names, seq, projection=(0, 1))
        probes.append(dict(q=q, **row(logits[0].float())))
        del store
    result = dict(
        model=info,
        first_five=prefixes,
        candidates=ids,
        reference=row(ref),
        probes=probes,
    )
    with args.output.open("x") as dst:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=dst)
    print(result["reference"], probes)


if __name__ == "__main__":
    main()
