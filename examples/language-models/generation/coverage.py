"""Full enumeration. The diagnostic controls deliberately change what is measured."""
from copying import options, ALL, HELD, TRAIN, VOCAB, batch, train, load, observe, objective
import torch
from collections import Counter


def reply(rows, key):
    r = rows[key]
    return ''.join(VOCAB[i] for i in r["greedy"]) + ('' if r["reason"] == 'eos' else '*')


def study(texts, seeds):
    counts = Counter()
    for seed in seeds:
        m = train(texts, seed)
        rows = observe(m, ALL)
        key = tuple(reply(rows,t) for t in ALL)
        counts[key] += 1
        if len(texts) == 3 and key[-1] == "乙止":
            print("unseen 乙甲 answered correctly at seed", seed)
        if seed == 17:
            print("seed 17", "NLL per target", [(t, round(sum(r["nll"])/2, 6)) for t,r in rows.items()])
    for result, count in counts.most_common():
        print(count, *result)


if __name__ == "__main__":
    path = options().snapshot
    seeds = range(32)
    print("columns", ALL, "seeds", seeds)
    for texts in (TRAIN, TRAIN*2, TRAIN+HELD[:1], ALL):
        print("train", texts)
        study(texts, seeds)
    model = load(path)
    with torch.no_grad():
        print("mean row NLL on uniform prompts", objective(model, ALL).item())
        x, y = batch(HELD)
        a, _ = model(x)
        x = x.clone()  # the target is a view of the same token matrix
        x[:, 3] = 7 - x[:, 3]
        b, _ = model(x)
        print("swap supplied answer, row-wise max |Δlogit|", (a-b).abs().amax((0,2)).tolist())
        assert torch.equal(a[:, :3], b[:, :3])
        print("last input as answer, gold", y[:, 0].tolist(), "read from input", batch(HELD)[0][:, 3].tolist())
        print("last input as answer with prompt only", x[:, 2].tolist())
