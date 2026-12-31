"""Read both ranks after shutdown. Reconstruct logical coordinates separately."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from run import save
from weights import SMALL, QWEN
from reference import fixture, huggingface


def tv(a, b):
    return float((a.double().softmax(-1) - b.double().softmax(-1)).abs().sum() / 2)


def positions(a, b):
    assert len(a) in (len(b), len(b) + 1)
    x = a.new_empty((len(a) + len(b), *a.shape[1:]))
    x[0::2] = a
    x[1::2] = b
    return x


def relative(x, y):
    return float((x - y).norm() / y.norm().clamp(min=1e-8))


@torch.no_grad()
def compare(root, model):
    from move import request

    torch.set_num_threads(2)
    c = QWEN if model else SMALL
    ids = request(model)
    n = len(ids)
    meta = dict(
        prompt=ids,
        torch=str(torch.__version__),
        layers=c.layers,
        heads=c.kv_heads,
        dim=c.dim,
    )
    workers = [torch.load(root / f"rank{r}.pt", weights_only=True) for r in range(2)]
    unit = 2 * c.dim * c.layers * 4
    for r, w in enumerate(workers):
        for mode, b in w.items():
            assert b["selected"] == workers[1 - r][mode]["selected"]
            source = (
                b["selected"] if mode in ["heads", "free"] else w["heads"]["selected"]
            )
            assert b["inputs"] == source[:3]
            if mode == "heads":
                continue
            assert b["sent"] == ((n + r) // 2) * (c.kv_heads // 2) * unit
            assert b["reserved"] == 16 * c.kv_heads * unit
            assert len(b["traffic"]) == 3 * c.layers
            for j, row in enumerate(b["traffic"]):
                t = n + j // c.layers
                assert row == dict(
                    position=t,
                    layer=j % c.layers,
                    new_kv=int(t % 2 != r) * c.kv_heads * c.dim * 4,
                    query=c.q_heads // 2 * c.dim * 4,
                    answer=c.q_heads // 2 * (c.dim + 1) * 4,
                    ordered=b["trace"][t - n + 1][f"kv{j%c.layers}"].nbytes,
                )
            assert b["writes"] == [
                [j, i, ((2, 0, 3, 1), (1, 3, 0, 2))[r][j // 8], (j // 2) % 4]
                for j in range(n, n + 3)
                if j % 2 == r
                for i in range(c.layers)
            ]

    def trace(mode, j, key):
        a, b = [w[mode]["trace"][j][key] for w in workers]
        if key == "logits":
            return torch.cat([a, b])
        if key.startswith("kv"):
            return (
                torch.cat([a, b], 1) if mode == "heads" or j == 0 else positions(a, b)
            )
        assert torch.equal(a, b)
        return a

    lost = []
    for i in range(c.layers):
        src = trace("heads", 0, f"kv{i}")
        for m in ["free", "fixed", "duplicate"]:
            assert torch.equal(src, trace(m, 0, f"kv{i}"))
            moved = positions(*(w[m]["moved"][i] for w in workers))
            assert moved.shape == src.shape
            if m == "duplicate" and i == 0:
                assert torch.equal(moved[0], src[2]) and torch.equal(moved[1:], src[1:])
                lost = [i, 0, int((moved[0] != src[0]).any(-1).any(-1).sum())]
                assert lost[-1] > 0
            else:
                assert torch.equal(moved, src)
            assert torch.equal(moved, trace(m, 3, f"kv{i}")[:n])
    meta.update(
        sent=[w["free"]["sent"] for w in workers],
        reserved=[w["free"]["reserved"] for w in workers],
        writes=[
            [x[0], r, *x[2:]]
            for r, w in enumerate(workers)
            for x in w["free"]["writes"]
            if x[1] == 0
        ],
        duplicate=lost,
        tokens={k: b["selected"] for k, b in workers[0].items()},
    )
    dense = huggingface(model, meta) if model else fixture()
    steps = []
    for j in range(4):
        fixed = trace("fixed", j, "logits")
        base = trace("heads", j, "logits")
        bad = trace("duplicate", j, "logits")
        truth = dense(torch.tensor(ids))
        row = dict(
            length=len(ids),
            tp=tv(base, truth["logits"]),
            cp=tv(fixed, truth["logits"]),
            same_prefix=tv(fixed, base),
            fault=tv(fixed, bad),
            fault_tp=tv(base, bad),
            fault_dense=tv(truth["logits"], bad),
            greedy=[int(x.argmax()) for x in [truth["logits"], base, fixed, bad]],
        )
        if j == 0:
            assert torch.equal(base, fixed) and torch.equal(base, bad)
        else:
            # Bytes per rank over all layers, for one fixed-prefix run.
            row["traffic"] = []
            for w in workers:
                entries = w["fixed"]["traffic"][(j - 1) * c.layers : j * c.layers]
                size = {
                    k: sum(x[k] for x in entries)
                    for k in ("new_kv", "query", "answer", "ordered")
                }
                size["heads_cache"] = sum(
                    w["heads"]["trace"][j][f"kv{i}"].nbytes for i in range(c.layers)
                )
                row["traffic"].append(size)
        for m, k in zip(
            ["heads", "fixed", "duplicate"], row["greedy"][1:], strict=True
        ):
            assert meta["tokens"][m][j] == k
        assert meta["tokens"]["free"][j] == int(fixed.argmax())
        assert torch.equal(fixed, trace("free", j, "logits"))
        assert max(row["tp"], row["cp"], row["same_prefix"]) < 0.001
        assert len(set(row["greedy"][:3])) == 1
        worst = delta = 0.0
        first = None
        for i in range(c.layers):
            for label in ("kv", "attn", "out"):
                key = f"{label}{i}"
                x = trace("fixed", j, key)
                assert torch.equal(x, trace("free", j, key))
                if label == "kv":
                    assert len(x) == len(ids)
                    delta = max(delta, relative(x, truth[key]))
                else:
                    worst = max(worst, relative(x[-1], truth[key][-1]))
                if first is None and not torch.equal(
                    x[-1], trace("duplicate", j, key)[-1]
                ):
                    first = key
        assert max(worst, delta) < 0.003
        assert first == ("attn0" if j else None)
        assert (row["fault"] > 0) == bool(j)
        row.update(kv_rel=delta, hidden_rel=worst, first=first)
        steps.append(row)
        print(j, row)
        ids = ids + [int(base.argmax())]
    meta["steps"] = steps
    save(root / "result.json", meta)
