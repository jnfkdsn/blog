"""Qwen3 paged continuation. Supply Q3 and XFER as in the first chapters."""

import os
from pathlib import Path
import sys
import json
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "first"))
import device as first


def load():
    root = Path(os.environ["Q3"])
    net = (
        first.Qwen3ForCausalLM.from_pretrained(
            root, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    return net, first.Tokenizer.from_file(str(root / "tokenizer.json"))


def save(name, data):
    root = Path(os.environ["RUN_DIR"])
    root.mkdir(exist_ok=True, parents=True)
    with (root / (name + ".json")).open("x") as f:
        json.dump(
            dict(
                rev=first.REV,
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                data=data,
            ),
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


@torch.no_grad()
def main():
    net, tok = load()
    tokens = {n: tok.encode(text).ids for n, text in first.PROMPT.items()}

    def trial(order, corrupt=False):
        s = first.Session(net, tok, tokens, order=[2, 0, 1, 3])
        s.turn("AB")
        s.pool.drop("B")
        s.pool.open("C")
        if "_" in order:
            s.pool.open("_")
            s.ids["_"] = [100, 101]
        take = []
        offset = 0
        for n in order:
            offset += len(s.ids[n]) - s.pool.current(n).length
            take.append(offset - 1)
        pick = tuple(take[order.index(n)] for n in "CA")
        log = {}
        logits = first.append(
            net, s.store, s.work, list(order), [s.ids[n] for n in order], projection=pick, audit=log
        )
        log.update(order=order, take=pick)
        assert all(abs(x) < float("inf") for x in logits.abs().amax(-1).tolist())
        # Deliberately replay a tail store to the wrong, still live, location
        # after computing the current output. No racing device accesses.
        if "_" in order:
            p, j = s.pool.current("_").locate(1, 16)
            a, k = s.pool.current("A").locate(16, 16)
            log.update(tail=[p, j], target=[a, k])
            if corrupt:
                s.store.kv[:, a, :, k].copy_(s.store.kv[:, p, :, j])
            s.pool.drop("_")
        state = []
        for name in "CA":
            t = s.pool.current(name)
            pairs = [t.locate(j, 16) for j in range(t.length)]
            state.append(torch.stack([s.store.kv[:, p, :, k] for p, k in pairs]))
        # Force the SAME next inputs for every variant, including the bad one.
        nxt = first.append(
            net, s.store, s.work, ["C", "A"], [s.ids["C"] + [882], s.ids["A"] + [11]]
        )
        return logits, nxt, state, log

    baseline = trial("CA")
    safe = trial("A_C")
    fault = trial("A_C", True)
    back = trial("C_A")
    assert torch.equal(fault[0], safe[0])

    def compare(u, ref):
        return dict(
            now=[first.distance(a, b) for a, b in zip(u[0], ref[0], strict=True)],
            next=[first.distance(a, b) for a, b in zip(u[1], ref[1], strict=True)],
            changed_positions=[
                (x != y).flatten(1).any(-1).nonzero().flatten().tolist()
                for x, y in zip(u[2], ref[2], strict=True)
            ],
        )

    out = dict(
        feed=[882, 11],
        rows=[t[3] for t in (baseline, safe, back)],
        padded=compare(safe, baseline),
        reordered=compare(back, baseline),
        bad=compare(fault, safe),
    )
    for name in ("padded", "reordered"):
        assert max(a["tv"] for k in ("now", "next") for a in out[name][k]) < 0.02
    assert out["bad"]["changed_positions"] == [[], [16]]
    assert out["bad"]["next"][1]["tv"] > 1e-5 and out["bad"]["next"][0]["tv"] == 0
    save("rows", out)
    print("bad", out["bad"])


if __name__ == "__main__":
    main()
