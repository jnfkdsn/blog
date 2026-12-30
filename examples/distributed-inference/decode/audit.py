"""Post-run only. Reassemble PP/TP evidence, never feed the dense oracle to the workers."""

import torch
from reference import fixture, huggingface
from run import save
from weights import QWEN, SMALL


def distance(x, y):
    def p(z):
        return z.double().softmax(-1)

    return float((p(x) - p(y)).abs().sum() / 2)


def half_kv(c):
    return (c.layers // 2) * (c.kv_heads // 2) * c.dim * 2 * 4


@torch.no_grad()
def compare(root, path):
    from pipeline import MODES, initial, plan, ticket

    torch.set_num_threads(2)
    c = QWEN if path else SMALL
    meta = dict(
        model="qwen" if path else "fixture",
        torch=str(torch.__version__),
        split=c.layers // 2,
        width=c.width,
        vocab=c.vocab,
        prompt=initial(c),
    )
    dense = huggingface(path, meta) if path else fixture()
    grid = [
        [torch.load(root / f"stage{s}-{j}.pt", weights_only=True) for j in range(2)]
        for s in range(2)
    ]
    meta["ranks"] = [[f["rank"] for f in pair] for pair in grid]
    assert sorted(sum(meta["ranks"], [])) == list(range(4))
    messages, comparisons, deliveries = [], [], []
    ids = initial(c)
    lengths = {"A": 32, "B": 6}
    max_scores = max_tv = max_hidden = max_kv = 0.0
    for idx in range(6):
        t, b = divmod(idx, 2)
        keys = plan(t, b)
        inputs = [ids[r][i] for r, i in keys]
        for r, i in keys:
            assert lengths.get(r, 0) == i
            lengths[r] = i + 1

        traces = {}
        for mode in MODES:
            rec = [[p["records"][mode]["steps"][idx] for p in pair] for pair in grid]
            z = torch.cat([p["tensors"]["scores"] for p in rec[1]], dim=1)
            assert z.shape == (2, c.vocab) and torch.isfinite(z).all()
            chosen = z.argmax(1).tolist()
            for s, pair in enumerate(rec):
                for p in pair:
                    assert p["inputs"] == (inputs if s == 0 else [])
                    assert p["lengths"] == lengths and p["selected"] == chosen
                    assert p["ticket"] == ticket(t, b, keys)
                    ops = ["AG", "RS"] * c.layers
                    expected = ["RS"] + ops if s == 0 else ops + ["AG", "MAX", "MIN"]
                    advance = len(ops) + int(s == 0)
                    replay = int(t == 2 and mode == "repair")
                    lo = advance * (1 + replay) + idx * len(expected)
                    assert p["ops"] == expected and p["seq"] == [lo, lo + len(expected)]
            merged = {}
            for s, pair in enumerate(rec):
                for k in pair[0]["tensors"]:
                    if k == "scores":
                        continue
                    merged[k] = torch.cat([p["tensors"][k] for p in pair], dim=0)
            traces[mode] = z, merged
        scores, actual = traces["clean"]
        chosen = scores.argmax(1).tolist()
        messages.append(
            dict(
                step=t,
                batch=b,
                rows=[f"{r}:{i}" for r, i in keys],
                inputs=inputs,
                selected=chosen,
                dense_tv=[],
                repair_seq=[
                    pair[0]["records"]["repair"]["steps"][idx]["seq"] for pair in grid
                ],
                lengths=dict(lengths),
                seq=[pair[0]["records"]["clean"]["steps"][idx]["seq"] for pair in grid],
            )
        )
        for j, (r, i) in enumerate(keys):
            assert len(ids[r]) == i + 1
            ref = dense(torch.tensor(ids[r]))
            dz = float((scores[j] - ref["logits"]).abs().max())
            tv = distance(scores[j], ref["logits"])
            max_scores = max(max_scores, dz)
            messages[-1]["dense_tv"].append(tv)
            max_tv = max(max_tv, tv)
            assert tv < 0.001 and chosen[j] == int(ref["logits"].argmax())
            for layer in range(c.layers):
                for typ in ("attn", "out", "kv"):
                    k = f"{typ}{layer}"
                    value = actual[f"{k}.{r}"] if typ == "kv" else actual[k][j]
                    truth = ref[k][-1]
                    err = float((value - truth).norm() / truth.norm().clamp(min=1e-8))
                    if typ == "kv":
                        max_kv = max(max_kv, err)
                    else:
                        max_hidden = max(max_hidden, err)
                    assert err < 0.003, (k, r, err)
            if r != "A":
                ids[r].append(chosen[j])
                deliveries.append([r, i + 1, chosen[j]])

            for mode in ("swap", "repair"):
                logits, state = traces[mode]
                changes = {}
                for k, x in actual.items():
                    if "." in k and not k.endswith("." + r):
                        continue
                    diff = (x - state[k]).abs()
                    err = float((diff if "." in k else diff[j]).max())
                    if err:
                        changes[k] = err
                delta = distance(scores[j], logits[j])
                if b or not t or (t == 2 and mode == "repair"):
                    assert not changes and delta == 0
                else:
                    first = f"out{c.layers//2-1}" if t == 1 else f"attn{c.layers//2}"
                    assert next(iter(changes)) == first and delta > 0
                if b == 0 and t:
                    if t == 1 and j == 0 and mode == "swap":
                        out = f"out{c.layers//2-1}"
                        meta["row_sum_error"] = float(
                            (actual[out].sum(0) - state[out].sum(0)).abs().max()
                        )
                    k = f"kv{c.layers//2}.{r}"
                    dk, dv = (actual[k] - state[k]).abs().unbind(1)
                    comparisons.append(
                        dict(
                            step=t,
                            req=r,
                            mode=mode,
                            token=inputs[j],
                            first=next(iter(changes), None),
                            peak=next(iter(changes.values()), 0),
                            key=float(dk.max()),
                            value=float(dv.max()),
                            tv=delta,
                            clean=chosen[j],
                            winner=int(logits[j].argmax()),
                        )
                    )
    for s, pair in enumerate(grid):
        for p in pair:
            for m, a in p["records"].items():
                assert a["peak_pending"] == 2
                assert a["kv"] == sum(lengths.values()) * half_kv(c)
                if path:
                    assert a["weights"] == 751695872 + s * 4096
                assert a["delivered"] == (deliveries if s == 0 and m == "clean" else [])
    result = dict(
        **meta,
        peak_pending=2,
        stage_bytes=[
            [{k: p["records"]["clean"][k] for k in ("weights", "kv")} for p in pair]
            for pair in grid
        ],
        messages=messages,
        delivered=deliveries,
        independent=dict(
            logit_abs=max_scores, tv=max_tv, hidden_rel=max_hidden, kv_rel=max_kv
        ),
        comparisons=comparisons,
    )
    save(root / "result.json", result)
    print(result["independent"], comparisons)
