"""Read only selected logits in a separate reproduction of the long burst."""

import argparse, json
from pathlib import Path
from engine import BASE, start, add
from observe import watch
from measure import batch, drain


def locate(e):
    c = e.engine_core.engine_core
    r = c.model_executor.driver_worker.model_runner
    current = {}
    saves = []
    # Positions are the last model input, not the ID that will be sampled.
    targets = {"2": 706, "1": 718}

    def inputs(call, b):
        k = b.num_reqs
        current.update(
            names=[names[u] for u in b.req_ids],
            starts=b.query_start_loc_np[: k + 1].tolist(),
            ids=b.input_ids[: b.num_tokens].clone(),
            pos=b.positions[: b.num_tokens].clone(),
            take=b.logits_indices.clone(),
            padded=b.num_tokens_after_padding,
        )
        return call(b)

    def scores(call, h):
        z = call(h)
        saves.append(dict(**current, z=z.detach().clone()))
        return z

    watch(r, "prepare_attn", inputs)
    watch(r.model_state, "compute_sample_logits", scores)
    names = batch(e, "burst")
    answers = drain(e)["tokens"]

    def reduce():
        result = []
        for b in saves:
            assert tuple(b["z"].shape) == (len(b["names"]), 151936)
            for j, name in enumerate(b["names"]):
                pos = int(b["pos"][b["take"][j]])
                if pos != targets.get(name):
                    continue
                z = b["z"][j].float().cpu()
                top = z.argsort(descending=True, stable=True)[:5]
                result.append(
                    dict(
                        request=name,
                        pos=pos,
                        top=top.tolist(),
                        scores=z[top].tolist(),
                        names=b["names"],
                        starts=b["starts"],
                        last=[int(b["ids"][i]) for i in b["take"].tolist()],
                        padded=b["padded"],
                    )
                )
        assert len(result) == 2
        return result

    rows = reduce()
    saves.clear()
    # Append the SAME realized prefix up to its first disagreement; prefill it
    # as part of a prompt. Changes the batching history, not the logical inputs.
    assert e.reset_prefix_cache()
    names = {}
    for key, pos in targets.items():
        base = int(key) * 1000 + 400
        ids = list(range(base, base + 704)) + answers[key][: pos + 1 - 704]
        names[add(e, key, ids, 1)] = key
    replay = drain(e)["tokens"]
    return dict(answers=answers, rows=rows, replay=replay, rerun=reduce())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("ae", "ag", "guard"))
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE / "runs/regression")
    a = p.parse_args()
    root = a.root.resolve()
    target = root / ("diverge-" + a.mode)
    target.mkdir(parents=True)
    engine, data = start(a.model, a.mode, "fixed", root)
    try:
        data.update(**locate(engine))
        (target / "run.json").write_text(json.dumps(data, indent=2) + "\n")
        print(data["rows"])
    finally:
        engine.engine_core.shutdown()
