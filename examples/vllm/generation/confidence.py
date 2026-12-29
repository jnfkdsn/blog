"""Feed controlled logits and measured acceptance lengths to the online estimator."""

import argparse
import json
from pathlib import Path

import torch
import vllm
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    OnlineAcceptanceEstimator,
)


def trial(batch):
    slots = torch.tensor(batch["slots"], device="cuda", dtype=torch.int32)
    n = len(slots)
    cap = max(batch["slots"]) + 1
    estimator = OnlineAcceptanceEstimator(cap, 2, torch.device("cuda"))
    # All requests see the same maximum. Swap labels in the second row.
    q = torch.tensor([[0.75, 0.25], [0.25, 0.75], [0.75, 0.25]], device="cuda")
    logits = q.log()
    temp = torch.ones(cap, device="cuda")
    scores = torch.zeros((n, 2), device="cuda")

    def predict():
        for j in range(2):
            estimator.predict(
                logits,
                slots,
                torch.tensor(j, device="cuda", dtype=torch.int32),
                scores,
                temp,
            )
        return scores.tolist()

    outputs = torch.tensor(batch["valid"], device="cuda", dtype=torch.int32)
    rejected = torch.tensor(batch["rejected"], device="cuda", dtype=torch.int32)
    data = dict(
        q=q.tolist(),
        before=predict(),
        features=estimator.features[slots.long()].tolist(),
        interval=estimator.REFIT_INTERVAL,
        slots=batch["slots"],
    )
    # Reuse the same pattern to expose exactly one fit, not to assess accuracy.
    for i in range(estimator.REFIT_INTERVAL):
        estimator.step(slots, outputs, rejected)
        if i == 0:
            data.update(
                observed=estimator.counts.tolist(),
                gradient=estimator.grad[:, 1].tolist(),
            )
        if i == estimator.REFIT_INTERVAL - 2:
            data["before_fit"] = estimator.counts.tolist()
    data.update(
        after=predict(),
        fit_count=estimator._refits,
        slope=estimator.slope.item(),
        intercepts=estimator.intercepts.tolist(),
        remaining=estimator.counts.tolist(),
    )
    return data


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
    x = json.loads((a.root / "async.json").read_text())
    data = trial(x["steps"][1]["device"])
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out / "confidence.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
