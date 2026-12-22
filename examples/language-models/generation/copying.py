"""A five-symbol decoder trained on two-character prompts. Single-threaded CPU."""
from pathlib import Path
import sys
import argparse
import json
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
# Adding all of examples/ would also expose triton/ as a Python namespace.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared" / "models"))
from mini_decoder import MiniDecoder
VOCAB = "垫始止甲乙"
TRAIN, HELD = ("甲甲", "乙乙"), ("甲乙", "乙甲")
ALL = TRAIN + HELD
CFG = dict(vocab=5, d=16, heads=4, f=24, layers=2)
SNAPSHOT = HERE / "results/copy.json"


def initialize(seed=17):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    return MiniDecoder(**CFG).double()


def batch(texts):
    assert all(len(x) == 2 and set(x) <= set("甲乙") for x in texts)
    rows = [[1, VOCAB.index(a), VOCAB.index(b), VOCAB.index(a), 2] for a, b in texts]
    t = torch.tensor(rows)
    return t[:, :-1], t[:, 3:]


def objective(net, texts):
    x, y = batch(texts)
    scores, _ = net(x)
    return F.cross_entropy(scores[:, 2:].flatten(0, 1), y.flatten())


@torch.no_grad()
def observe(net, texts):
    x, y = batch(texts)
    z, _ = net(x)
    lp = z[:, 2:].log_softmax(-1)
    prompt = x[:, :3]
    first = net(prompt)[0][:, -1]
    torch.testing.assert_close(first, z[:, 2])
    chosen = first.argmax(-1)
    # Evaluate EOS after each actual first choice. Do not continue a finished row.
    result = {}
    for i, text in enumerate(texts):
        a = int(chosen[i])
        reply = [a]
        if a != 2:
            again = torch.cat((prompt[i], chosen[i:i+1]))[None]
            reply.append(int(net(again)[0][0, -1].argmax()))
        result[text] = dict(input=x[i].tolist(), targets=y[i].tolist(),
                            logits=z[i, 2:].tolist(), probabilities=lp[i].exp().tolist(),
                            nll=(-lp[i, [0, 1], y[i]]).tolist(),
                            greedy=reply, reason="eos" if reply[-1] == 2 else "limit")
    return result


def train(texts=TRAIN, seed=17, steps=20, verbose=False):
    net = initialize(seed)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, foreach=False)
    start = net.embedding.weight.detach().clone()
    for step in range(steps + 1):
        loss = objective(net, texts)
        if verbose and step in (0, 1, 2, 5, 10, 20, steps):
            p = [r["probabilities"][0][3] for r in observe(net, ALL).values()]
            print("step", step, "NLL", round(loss.item(), 8), "P(甲)",
                  [round(v, 7) for v in p], "ΔE[甲,0]",
                  round((net.embedding.weight[3, 0] - start[3, 0]).item(), 8))
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def options(*, question=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT, help="copying.py JSON export")
    if question:
        parser.add_argument("--prompt", choices=ALL, default="甲乙")
    return parser.parse_args()


def load(path=SNAPSHOT):
    save = json.loads(Path(path).read_text(encoding="utf-8"))
    if save["vocab"] != VOCAB or save["config"] != CFG:
        raise ValueError("Expected the five-symbol MiniDecoder configuration in copying.py")
    net = initialize()
    net.load_state_dict({k: torch.tensor(v, dtype=torch.double) for k, v in save["state"].items()})
    return net.eval()


def first_update(seed=17):
    m = initialize(seed)
    x, y = batch(TRAIN)
    z = m(x)[0][:,2:]
    losses = F.cross_entropy(z.flatten(0,1), y.flatten(), reduction="none")
    parts = [torch.autograd.grad(term/len(losses),m.embedding.weight,retain_graph=True)[0][3,0]
             for term in losses]
    losses.mean().backward()
    torch.testing.assert_close(sum(parts), m.embedding.weight.grad[3,0])
    print("E[甲,0] contributions to the mean", [float(p) for p in parts],"sum",sum(parts).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="write a fresh JSON snapshot")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("steps must be nonnegative")
    if args.export and args.export.resolve() == SNAPSHOT.resolve():
        parser.error("use a separate path for your checkpoint")
    print(torch.__version__, f"CPU, float64, seed {args.seed}, SGD, lr=0.1, momentum=0.9")
    print("prompt order", ALL)
    first_update(args.seed)
    net = train(seed=args.seed, steps=args.steps, verbose=True)
    rows = observe(net, ALL)
    print("parameters", sum(p.numel() for p in net.parameters()))
    for texts in (TRAIN, HELD):
        print("prompts", texts, "loss per token", objective(net, texts).item())
        for t in texts:
            r = rows[t]
            print(t, r["input"], "→", r["targets"], "nll", r["nll"],
                  "generated", r["greedy"], r["reason"])
            for row in r["probabilities"]:
                print(" ", ["%.9g" % value for value in row])
    if args.export:
        data = dict(vocab=VOCAB, config=CFG, train=TRAIN, held=HELD, step=args.steps,
                    rows=rows, state={k: v.tolist() for k,v in net.state_dict().items()})
        # Older files omitted the seed. Keep the original export byte-compatible.
        if args.seed != 17:
            data["seed"] = args.seed
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
