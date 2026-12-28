"""Real target network, fixed-width tree verification, then consume compacted KV."""

import torch
import torch.nn.functional as F
from tail_rows import first, load, save
from engine.qwen3 import Group, Forward

parents = [-1, 0, 0, 1, 1, 2, 2, None]
paths = []
for i, p in enumerate(parents):
    paths.append([] if p is None else [i] if p < 0 else paths[p] + [i])


def ids(seq):
    return torch.tensor([seq], device="cuda", dtype=torch.long)


def choices(logits):
    # Target law restricted to top three at temperature 2.
    v, t = logits.double().topk(3)
    return dict(tokens=t.tolist(), cuts=(v / 2).softmax(0).cumsum(0)[:2].tolist())


def choose(row, u):
    return row["tokens"][sum(c <= u for c in row["cuts"])]


def walk(law, nodes, draws, stop=None):
    root = 0
    consumed = [root]
    emitted = []
    for u in draws:
        new = choose(law[root], u)
        emitted.append(new)
        if new == stop:
            return dict(keep=consumed, output=emitted, terminal=True)
        child = next((i for i, p in enumerate(parents) if p == root and nodes[i] == new), None)
        if child is None:
            return dict(keep=consumed, output=emitted, terminal=False)
        consumed.append(child)
        root = child
    raise AssertionError("insufficient draws")


class Tree:
    def __init__(self, net, old, prompt, nodes):
        b = len(prompt)
        full = Group.allocate(net, ids(prompt + nodes))
        self.kv = full.store
        self.kv[..., :b, :].copy_(old.store)
        self.b = b
        self.mask = torch.zeros((8, b + 8), device="cuda", dtype=torch.bool)
        for i, path in enumerate(paths):
            if path:
                self.mask[i, :b] = True
                self.mask[i, [b + j for j in path]] = True
            else:
                self.mask[i, b + i] = True
        self.f = Forward([(full, b, b + 8)], "all", paged=self)
        self.f.pos = ids([b + len(path) - 1 if path else 0 for path in paths])

    def __call__(self, layer, q, k, v):
        keys, values = self.kv[layer].unbind()
        keys[..., self.b :, :].copy_(k.transpose(0, 1))
        values[..., self.b :, :].copy_(v.transpose(0, 1))
        y = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], keys, values, attn_mask=self.mask, enable_gqa=True
        )
        return y[0].transpose(0, 1).reshape(8, -1)


@torch.no_grad()
def main():
    net, tok = load()
    prompt = tok.encode("She opened the window and looked").ids
    pending = tok.encode(" at").ids
    assert len(pending) == 1
    b = len(prompt)

    def ref(seq):
        return net(input_ids=ids(seq), use_cache=False).logits[0, -1]

    # The proposal is fixed before verification. Generate it with an oracle
    # for coverage, never use this preparation to claim a speedup.
    nodes = pending[:]

    def seq(path):
        return prompt + [nodes[i] for i in path]

    for p in (0, 1, 2):
        nodes += choices(ref(seq(paths[p])))["tokens"][:2]
    nodes.append(0)
    old = Group.allocate(net, ids(prompt))
    Forward([(old, 0, b)], "none")(net)
    call = Tree(net, old, prompt, nodes)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call.f(net)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            hold = call.f(net)
        g.replay()
        y = hold.clone()
        valid = call.mask.clone()
        call.mask[2, b + 1] = True
        g.replay()
        wrong = hold.clone()
        call.mask.copy_(valid)
        call.f.ids[7] = 17
        g.replay()
        assert torch.equal(hold[:7], y[:7])
        right = call.kv[..., [b, b + 2, b + 5, b + 6], :].clone()
        call.f.ids[1] = 17
        g.replay()
        assert torch.equal(hold[[0, 2, 5, 6]], y[[0, 2, 5, 6]])
        assert torch.equal(call.kv[..., [b, b + 2, b + 5, b + 6], :], right)
        call.f.ids[1] = nodes[1]
        g.replay()
    torch.cuda.current_stream().wait_stream(stream)
    law = [choices(z) for z in y[:7]]
    direct = [ref(seq(path)) for path in paths[:7]]
    check = [first.distance(x, r) for x, r in zip(y[:7], direct, strict=True)]
    print("tree", nodes, b, law, flush=True)
    print("reference", check, flush=True)
    assert max(x["tv"] for x in check) < 0.05
    damaged = [first.distance(x, r) for x, r in zip(wrong[:7], y[:7], strict=True)]
    assert [i for i, x in enumerate(damaged) if x["changed"]] == [2, 5, 6]

    def step(keep, next_id):
        tokens = seq(keep) + [next_id]
        new = Group.allocate(net, ids(tokens))
        indices = list(range(b)) + [b + i for i in keep]
        new.store[..., :-1, :].copy_(call.kv.index_select(4, ids(indices).flatten()))
        last = len(tokens) - 1
        return Forward([(new, last, last + 1)])(net)[0]

    # Uniform inputs are held fixed for both calls in each comparison.
    experiments = []
    for draws in ([0.99, 0.5, 0.25], [0.5, 0.99, 0.25], [0.921875, 0.125, 0.5]):
        trace = walk(law, nodes, draws)
        out = trace["output"]
        selected = trace["keep"]
        other = walk([choices(t) for t in direct], nodes, draws)
        assert trace == other
        true = ref(prompt + pending + out)
        actual = step(selected, out[-1])
        dense = step(list(range(len(selected))), out[-1])
        experiment = dict(
            draws=draws,
            trace=trace,
            direct=other,
            correct=first.distance(actual, true),
            contiguous=first.distance(dense, true),
            same_call=first.distance(dense, actual),
        )
        print("path", experiment, flush=True)
        experiments.append(experiment)
    stopped = walk(law, nodes, experiments[-1]["draws"], experiments[-1]["trace"]["output"][1])
    # Also retain a counterexample where the two numerical implementations disagree.
    inputs = [0.921875, 0.99]
    mismatch = [walk(target, nodes, inputs) for target in (law, [choices(t) for t in direct])]
    print("same draws", mismatch)
    assert all(x["correct"]["tv"] < 0.05 for x in experiments)
    assert [len(x["trace"]["keep"]) for x in experiments] == [1, 2, 3]
    assert experiments[-1]["contiguous"]["tv"] > experiments[-1]["correct"]["tv"]
    candidates = sorted(set(law[2]["tokens"] + choices(direct[2])["tokens"]))
    comparison = dict(
        tokens=candidates, tree=y[2, candidates].tolist(), direct=direct[2][candidates].tolist()
    )
    print("row2", comparison)
    save(
        "tree",
        dict(
            row2=comparison,
            prompt=prompt,
            nodes=nodes,
            parents=parents,
            pos=call.f.pos[0].tolist(),
            mask=valid[:, b:].int().tolist(),
            law=law,
            check=check,
            damaged=damaged,
            single=[choices(t) for t in direct],
            tests=experiments,
            stop=stopped,
            counter=dict(draws=inputs, results=mismatch),
        ),
    )


if __name__ == "__main__":
    main()
