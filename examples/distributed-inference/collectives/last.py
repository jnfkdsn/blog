"""Compare last-layer pruning at fixed prefixes. Run only on your own two captures."""

import argparse
import json
from pathlib import Path

import torch


def compare(original, trimmed):
    a, b = [
        json.loads((root / "result.json").read_text()) for root in (original, trimmed)
    ]
    assert b["request"] == dict(a["request"], last_only=True)
    assert not a["request"].get("last_only") and not a["request"]["fault"]
    assert a["audit"]["oracle"] == b["audit"]["oracle"]
    answer = []
    for i in range(a["request"]["steps"]):
        width = len(a["audit"]["steps"][i]["layers"])
        differences = []
        same_kv = []
        for rank in range(2):
            sa, sb = [run["fixed"][rank]["steps"][i] for run in (a, b)]
            assert sa["input"] == sb["input"] and sa["length"] == sb["length"]
            assert sa["kv_bytes"] == sb["kv_bytes"]
            u, v = [
                torch.load(root / f"rank{rank}-{i}.pt", weights_only=True)
                for root in (original, trimmed)
            ]
            assert u[f"out{width-1}"].size(0) == sa["rows"]
            assert v[f"out{width-1}"].size(0) == 1
            same_kv.append(
                all(torch.equal(u[f"kv{j}"], v[f"kv{j}"]) for j in range(width))
            )
            differences.append(float((u["logits"] - v["logits"]).abs().max()))
        answer.append(
            dict(
                length=sa["length"],
                all_kv_equal=same_kv,
                max_abs_logit_per_rank=differences,
                choices=[sa["token"], sb["token"]],
            )
        )
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("full", type=Path)
    p.add_argument("last", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(a.full, a.last), indent=2, allow_nan=False))
