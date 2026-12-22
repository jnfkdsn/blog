"""Revisit the two-row interventions of chapter 9. Use --also or --enumerate to investigate."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from decoder import VOCAB, Decoder, data, rms


@torch.no_grad()
def run(path, also, enumerate_sets):
    torch.set_num_threads(1)
    raw = json.loads(path.read_text(encoding="utf-8"))
    model = Decoder().double().eval()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.double) for k,v in raw.items()})
    rows = torch.tensor(list(data()))
    prompts, answers = rows[:, :8], rows[:, 8]
    pos = torch.arange(8)
    visible = pos[None,:] <= pos[:,None]
    first = model.blocks[0](model.embedding(prompts), pos, visible)

    def finish(x):
        h = model.blocks[1](x, pos, visible)
        return model.head(rms(h[:, 7], model.gain))

    logits = model(prompts)[:, 7]
    torch.testing.assert_close(finish(first), logits)
    # The source and donor must each solve their original prompt.
    good = logits.argmax(-1) == answers
    pairs = torch.where((prompts[:,None,7] == prompts[None,:,7]) &
                        (answers[:,None] != answers[None,:]) &
                        ((prompts[:,None,:] != prompts[None,:,:]).sum(-1) == 1) &
                        good[:,None] & good[None,:])
    src, dst = pairs
    record = (prompts[src] != prompts[dst]).long().argmax(-1)
    replace = (pos == record[:,None]) | (pos == 7)
    mixed = torch.where(replace[:,:,None], first[dst], first[src])
    missing = (finish(mixed).argmax(-1) != answers[dst]).nonzero().flatten()
    print("both originally correct", len(src), "two-row exceptions", len(missing))
    for i in missing.tolist():
        a, b, j = int(src[i]), int(dst[i]), int(record[i])
        print("old", *(VOCAB[t] for t in prompts[a]), "swap", j, "to", VOCAB[prompts[b,j]])
        extra = [n for n in range(7) if n != j]
        if also is None and not enumerate_sets:
            continue
        if enumerate_sets:
            sets = [s for k in range(7) for s in itertools.combinations(extra, k)]
        else:
            if not set(also) <= set(extra):
                raise ValueError(f"choose additional rows from {extra}")
            sets = [tuple(also)]
        h = mixed[i].expand(len(sets), -1, -1).clone()
        for k, s in enumerate(sets):
            h[k, list(s)] = first[b, list(s)]
        scores = finish(h)
        if enumerate_sets:
            torch.testing.assert_close(scores[-1], logits[b])
        ok = scores.argmax(-1) == answers[b]
        margin = scores[:, answers[b]] - scores[:, answers[a]]
        print("success", int(ok.sum()), "/", len(sets), "single successes",
              [s[0] for s, hit in zip(sets, ok) if len(s)==1 and hit])
        for s, hit, m in zip(sets, ok, margin):
            print(s, bool(hit), "new minus old", f"{m:.7f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path(__file__).parent/"results/state.json")
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--also", type=int, nargs="*")
    option.add_argument("--enumerate", action="store_true")
    args = parser.parse_args()
    run(args.snapshot, args.also, args.enumerate)
