"""A constructive lookup and three tests of a trained two-layer decoder. CPU, no training."""
import argparse
import json
import math
from pathlib import Path

import torch
from decoder import KEYS, VOCAB, Decoder, data, ids, rms


def hand_lookup(prompts, answers):
    # Only the three records participate. Match the NAME, even with duplicate colors.
    records = prompts[:, :3]
    names = records // 3
    colors = records % 3
    question = prompts[:, 7] - VOCAB.index("问甲")
    match = names == question[:, None]
    assert (match.sum(1) == 1).all()
    scores = match.double() * math.log(4.)
    values = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])[colors]
    out = (scores.softmax(-1)[:, None] @ values).squeeze(1)
    totals = torch.cat([out, 1-out.sum(-1, keepdim=True)], -1)
    assert torch.equal(totals.argmax(-1) + VOCAB.index("红"), answers)
    best, second = totals.topk(2).values.T
    print("manual lookup", len(answers), "min color margin", (best-second).min().item())
    scaled = (scores/math.sqrt(3)).softmax(-1)
    print("unadjusted 3D scaled lookup", scaled[match][0].item())
    torch.testing.assert_close((math.sqrt(3)*scores/math.sqrt(3)).softmax(-1),scores.softmax(-1))
    return match.long().argmax(1)


def rank_test(log, p, target, answers):
    w = log[0]["weights"][:, :, 7]
    hits = []
    for n in [8, 3]:
        # Count ties for first as a hit. Check whether any occur.
        part = w[:, :, :n]
        maximum = part.amax(-1, keepdim=True)
        assert ((part == maximum).sum(-1) == 1).all()
        hit = (part.argmax(-1) == target[:, None]).any(-1)
        print("first layer, columns", n, "any head selects record", int(hit.sum()),
              "no head", int((~hit).sum()))
        hits.append(hit)
    assert (~hits[0] | hits[1]).all()
    print("trained color predictions correct", int((p.argmax(-1) == answers).sum()))
    assert torch.equal(p.argmax(-1), answers)
    return ~hits[0]


def look_at_questions(prompts, log, p):
    result = []
    for key in KEYS:
        words = ["甲红", "乙蓝", "丙绿"] + ["·"]*4 + ["问"+key]
        row = (prompts == torch.tensor(ids(words))).all(-1).nonzero().item()
        col = KEYS.index(key)
        heads = [layer["weights"][row, :, 7] for layer in log]
        answer = VOCAB[int(p[row].argmax())]
        print(words[-1], "answer", answer, "p", p[row].max().item())
        for number, w in enumerate(heads, 1):
            print("layer", number, "correct column", [round(x, 7) for x in w[:, col].tolist()],
                  "top columns", w.argmax(-1).tolist())
        result.append(dict(words=words, weights=[w.tolist() for w in heads],
                           answer=answer, confidence=p[row].max().item()))
    return result


def residual_terms(model, prompts, layer):
    from torch.nn.functional import silu
    case = ids(["甲红", "乙蓝", "丙绿"] + ["·"]*4 + ["问甲"])
    row = (prompts == torch.tensor(case)).all(-1).nonzero().item()
    block = model.blocks[0]
    values = layer["v"][row]
    # Each 4-vector uses a disjoint slice of row 0 of the output matrix.
    outputs = torch.einsum("ht,htd->hd", layer["weights"][row, :, 7], values)
    slices = block.o.weight[0].reshape_as(outputs)
    terms = (outputs * slices).sum(-1)
    torch.testing.assert_close(terms.sum(), layer["a"][row, 7, 0])
    print("first attention, coordinate 0", terms.tolist(), "sum", terms.sum().item())
    y = rms(layer["r"][row, 7], block.n2)
    gate, up, down = block.gate(y), block.up(y), block.down.weight[0]
    contributions = silu(gate)*up*down
    torch.testing.assert_close(contributions.sum(), layer["f"][row, 7, 0])
    print("first FFN, coordinate 0, channel 0 gate/up/down",
          float(gate[0]), float(up[0]), float(down[0]),
          "term", float(contributions[0]), "sum", float(contributions.sum()))


def relative_weights(model):
    words = [[first, "乙蓝", "丙绿"] + ["·"]*4 + ["问甲"] for first in ["甲红", "甲蓝"]]
    log = []
    model(torch.tensor(list(map(ids, words))), log=log)
    for layer, item in enumerate(log, 1):
        pair = item["weights"][:, 0, 7, 1:3]
        q = item["q"][:, 0, 7]
        keys = item["k"][:, 0, 1:3]
        gap = (q*(keys[:, 0]-keys[:, 1])).sum(-1) / math.sqrt(q.size(-1))
        ratio = pair[:, 0]/pair[:, 1]
        torch.testing.assert_close(ratio, gap.exp())
        print("layer", layer, "weights", pair.tolist(), "ratio", ratio.tolist())
        if layer == 1:
            torch.testing.assert_close(ratio[0], ratio[1])


def patch_rows(model, prompts, target, answers, hidden, original, misses):
    # Each of 486 prompts has two counterfactual prompts with the same name
    # and a different color at that name. Never append an answer to the input.
    rows = torch.arange(len(prompts))
    by_prompt = {tuple(x): i for i, x in enumerate(prompts.tolist())}
    positions = torch.arange(8)
    mask = torch.ones(8, 8, dtype=torch.bool).tril()

    def finish(h):
        y = model.blocks[1](h, positions, mask)
        return model.head(rms(y[:, 7], model.gain)).softmax(-1)

    torch.testing.assert_close(finish(hidden), original)
    for choice in ["record", "question", "both", "all"]:
        success = []
        for step in [1, 2]:
            changed = prompts.clone()
            old = prompts[rows, target]
            changed[rows, target] = old//3*3 + (old+step)%3
            donor = torch.tensor([by_prompt[tuple(x)] for x in changed.tolist()])
            assert (answers[donor] != answers).all()
            mixed = hidden.clone()
            if choice in ["record", "both"]:
                mixed[rows, target] = hidden[donor, target]
            if choice in ["question", "both"]:
                mixed[:, 7] = hidden[donor, 7]
            if choice == "all":
                mixed = hidden[donor]
            p = finish(mixed)
            if choice == "all":
                torch.testing.assert_close(p, original[donor])
            success.append(p.argmax(-1) == answers[donor])
            case = ids(["甲红", "乙蓝", "丙绿"] + ["·"]*4 + ["问乙"])
            i = by_prompt[tuple(case)]
            print("乙蓝 ->", VOCAB[changed[i, 1]], "replace", choice,
                  "answer", VOCAB[p[i].argmax()], "p", round(p[i].max().item(), 6))
        followed = torch.stack(success)
        if choice == "both":
            for change, row in (~followed).nonzero().tolist():
                prompt = [VOCAB[t] for t in prompts[row]]
                new_color = (int(answers[row])-VOCAB.index("红")+change+1)%3
                print("two-row exception", prompt, "new color", VOCAB[VOCAB.index("红")+new_color])
        print(choice, "new answer", int(followed.sum()), "/", followed.numel(),
              "among first-layer misses", int(followed[:, misses].sum()), "/", 2*int(misses.sum()))


@torch.no_grad()
def main(output):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(23)
    state = Path(__file__).parent / "results/state.json"
    model = Decoder().eval()
    model.load_state_dict({k: torch.tensor(v) for k, v in json.loads(state.read_text()).items()})
    batch = torch.tensor(list(data()))
    prompts, answers = batch[:, :8], batch[:, 8]
    target = hand_lookup(prompts, answers)
    log = []
    p = model(prompts, log=log)[:, 7].softmax(-1)
    misses = rank_test(log, p, target, answers)
    cases = look_at_questions(prompts, log, p)
    residual_terms(model, prompts, log[0])
    relative_weights(model)
    patch_rows(model, prompts, target, answers, log[0]["out"], p, misses)
    if output:
        output.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="write data for the attention comparison")
    main(parser.parse_args().export)
