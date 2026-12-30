"""Offline audit, after both workers exited. Never participates in sampling."""

from pathlib import Path
import json
import sys
import torch

from run import save
from weights import SMALL, QWEN


def relative(actual, target):
    if actual.shape != target.shape or not torch.isfinite(actual).all():
        raise ValueError("bad tensor")
    return float(
        (actual - target).double().norm() / target.double().norm().clamp_min(1e-30)
    )


def top_two(scores):
    # Equal scores retain their original order (increasing global ID).
    return torch.argsort(scores, descending=True, stable=True)[:2]


def audit(root):
    cfg = json.loads((root / "request.json").read_text())
    oracle = json.loads((root / "teacher.json").read_text())
    c = SMALL if cfg["model"] == "fixture" else QWEN
    ranks = [json.loads((root / f"fixed{r}.json").read_text()) for r in range(2)]
    data = []
    for step in range(cfg["steps"]):
        full = torch.load(root / f"ref-{step}.pt", weights_only=True)
        local = [
            torch.load(root / f"rank{r}-{step}.pt", weights_only=True) for r in range(2)
        ]
        n = len(cfg["prompt"]) + step
        m = 1 if step else n

        def replicated(key, rows=m):
            return max(relative(t[key], full[key][-rows:]) for t in local)

        emb = replicated("embedding")
        errors = []
        for i in range(c.layers):
            kv = full[f"kv{i}"]
            pieces = kv.chunk(2, dim=1)
            rows = [
                relative(t[f"kv{i}"], part)
                for t, part in zip(local, pieces, strict=True)
            ]
            kept = 1 if cfg.get("last_only") and i == c.layers - 1 else m
            rows.extend([replicated(f"attn{i}", kept), replicated(f"out{i}", kept)])
            errors.append(rows)
        score = torch.cat([t["logits"] for t in local]).double()
        ref = full["logits"].double()
        order = top_two(ref)
        top = ref[order]
        for rank in ranks:
            rec = rank["steps"][step]
            if rec["length"] != n or rec["input"] != (
                cfg["prompt"] if not step else [oracle["tokens"][step - 1]]
            ):
                raise ValueError("prefix mismatch")
            if rec["token"] != int(score.argmax()):
                raise ValueError("selection mismatch")
        data.append(
            dict(
                length=n,
                embedding=emb,
                layers=errors,
                max_logit=float((score - ref).abs().max()),
                oracle_top2=order.tolist(),
                actual_top2=top_two(score).tolist(),
                margin=float(top[0] - top[1]),
                tv=float(0.5 * (ref.softmax(0) - score.softmax(0)).abs().sum()),
                expected=int(ref.argmax()),
                actual=int(score.argmax()),
            )
        )
    result = dict(
        oracle=oracle,
        columns=["kv0", "kv1", "attention_residual", "block_output"],
        steps=data,
    )
    save(root / "audit.json", result)
    for s in data:
        print(
            "audit",
            s["length"],
            s["expected"],
            s["actual"],
            "max |logit error|",
            s["max_logit"],
            "TV",
            s["tv"],
        )
    return result


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
