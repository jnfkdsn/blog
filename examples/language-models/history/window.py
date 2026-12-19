"""Reuse the exact 486 prompts and weights of chapter 9. No retraining."""
import json
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "transformer"))
from decoder import VOCAB, Decoder, data, ids, rms  # noqa: E402


def last(model, tokens, widths, scale=1):
    t = tokens.shape[-1]
    pos = torch.arange(t)
    delta = pos[:, None] - pos
    x = model.embedding(tokens)
    for layer, w in zip(model.blocks, widths, strict=True):
        x = layer(x, pos / float(scale), (delta >= 0) & (delta < w))
    return model.head(rms(x[:, -1], model.gain))


def reachable(t, widths):
    positions = {t}
    for w in reversed(widths):
        positions = {s for u in positions for s in range(max(0, u-w+1), u+1)}
    return sorted(positions)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    state = json.loads((here.parent / "transformer/results/state.json").read_text())
    model = Decoder().double().eval()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.double) for k, v in state.items()})
    examples = torch.tensor(list(data()))
    tokens, target = examples[:, :8], examples[:, 8]
    # IDs 0..8 form three color triples in key order, 10..12 ask for a key.
    # IDs 13..15 give the answer colors in the same order.
    slot = torch.where(tokens[:, :3] // 3 == tokens[:, 7:8] - 10)[1]
    assert slot.numel() == 486
    full = model(tokens)[:, -1]
    torch.testing.assert_close(last(model, tokens, (8, 8)), full)
    # Change the FIRST record's color only, retaining the name and the query.
    other = tokens.clone()
    other[:, 0] += torch.where(tokens[:, 0] % 3 == 2, -2, 1)
    for widths in ((8, 8), (4, 4), (5, 5), (8, 4), (4, 8)):
        z = last(model, tokens, widths)
        changed = last(model, other, widths)
        diff = (z - changed).abs().amax(-1)[slot == 0]
        hits = z.argmax(-1) == target
        ok = [int(hits[slot == i].sum()) for i in range(3)]
        moves = (z.argmax(-1) != changed.argmax(-1))[slot == 0]
        both = hits & (changed.argmax(-1) == other[:, 0] % 3 + 13)
        print(widths, "first record, changed top / 162", int(moves.sum()),
              "both right same question", int(both[slot == 0].sum()))
        print(widths, "reachable", reachable(7, widths), "correct / 162", ok,
              "max delta for first record", round(diff.max().item(), 6))
        if widths == (4, 4):
            assert torch.equal(z, changed) and ok[0] == 54
    for scale in (1, 2, 4):
        z = last(model, tokens, (8, 8), scale=scale)
        print("position divisor", scale, "correct / 486", int((z.argmax(-1) == target).sum()))

    # At the same distance, vary one distractor. Keep the answer and names fixed.
    subset = tokens[slot == 0]
    shifts = (subset[:, 1] - subset[:, 0]) % 3
    for w in ((5, 5), (8, 4), (4, 8)):
        hits = last(model, subset, w).argmax(-1) == target[slot == 0]
        for shift in range(3):
            mask = shifts == shift
            assert int(mask.sum()) == 54
            print(w, "distractor shift", shift, "correct / 54", int(hits[mask].sum()))
    test = torch.tensor([ids(["乙红", second, "甲红", "·", "·", "·", "·", "问乙"])
                         for second in ("丙红", "丙蓝", "丙绿")])
    for row, scores in zip(test, last(model, test, (8, 4))):
        print(" ".join(VOCAB[i] for i in row), VOCAB[scores.argmax()],
              "P(red)", round(scores.softmax(-1)[VOCAB.index("红")].item(), 5))

    # Keep all token identities, including the one asked about. Add real dot tokens, with no padding mask.
    for extra in (4, 12, 24):
        longer = torch.cat((tokens[:, :-1], tokens[:, 3:4].expand(-1, extra), tokens[:, -1:]), 1)
        n = longer.shape[1]
        print("length", n, "full, scaled, window5",
              [int((last(model, longer, w, s).argmax(-1) == target).sum())
               for w, s in [((n, n), 1), ((n, n), n / 8), ((5, 5), 1)]])


if __name__ == "__main__":
    main()
