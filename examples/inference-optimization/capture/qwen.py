"""Replay two real turns, taking independent snapshots of the endpoint and one layer."""
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from effects import attention, check_schema, read_pages, put
from observe import Trace, save, compare, snapshot

course = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(course / "first"))
import device as first
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM


class Record(TorchDispatchMode):
    """Copy all four rows just before Forward selects the two lm_head inputs."""
    def __init__(self):
        super().__init__()
        self.tails = []

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        if (fn == torch.ops.aten.index_select.default and args[0].shape == (4, 2048)
                and args[1] == 0 and args[2].numel() == 2):
            self.tails.append((args[0].clone(), args[2].clone()))
        return fn(*args, **(kwargs or {}))


class Tail(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm = model.model.norm
        self.head = model.lm_head
        self.scaled = False

    def forward(self, hidden, take):
        x = hidden.index_select(0, take)
        y = self.head(self.norm(x))
        if self.scaled:
            y = y * 0.5
        return y


def collect(net, tok):
    ids = {n: tok.encode(text).ids for n, text in first.PROMPT.items()}
    s = first.Session(net, tok, ids)
    rows = []
    # Prefix creation has already finished. Only instrument the two service turns.
    original = first.Marked

    class Watch(original):
        def __call__(self, i, q, k, v):
            if i != 0:
                return super().__call__(i, q, k, v)
            before = self.store.kv[i].clone()
            answer = super().__call__(i, q, k, v)
            rows.append((before, self.store.kv[i].clone(), self.where, q.clone(),
                         torch.stack((k, v), dim=1), answer.clone()))
            return answer

    mode = Record()
    first.Marked = Watch
    try:
        with mode:
            s.play()
    finally:
        first.Marked = original
    # Tuples of page numbers and (page, slot) pairs are lists in the published JSON.
    schedule = json.loads(json.dumps(s.report()))
    assert len(mode.tails) == len(rows) == 2
    for (x, pick), t in zip(mode.tails, schedule["turns"], strict=True):
        assert pick.tolist() == t["take"]
    return mode.tails, rows, s.logits, schedule


def endpoint(net, tails, gold):
    model = Tail(net).eval()
    audit = Trace()
    fn = torch.compile(model, backend=audit.backend, fullgraph=True, dynamic=False)
    results = []
    a, b = tails
    assert a[0].data_ptr() != b[0].data_ptr()
    for label, (x, pick), scale in [
            ("AB", a, False), ("CA", b, False), ("old index", (b[0], a[1]), False),
            ("stride", (b[0], b[1].repeat_interleave(2)[::2]), False),
            ("scaled", b, True), ("back", a, False)]:
        model.scaled = scale
        ref = model(x, pick)
        y, record = audit.invoke(fn, x, pick)
        assert torch.equal(y, ref)
        if label in ("AB", "CA"):
            assert torch.equal(y, gold[0 if label == "AB" else 1])
        d = [first.distance(u, v) for u, v in zip(y, gold[0 if label in ("AB","back") else 1],
                                                  strict=True)]
        results.append(dict(label=label, take=pick.tolist(), stride=pick.stride()[0],
                            scale=scale, **record, versus_original=d))
    checks = snapshot(Tail.forward, terms=("TENSOR_MATCH", "scaled", "variance_epsilon"),
                      bytecode=True)
    return dict(records=results, graphs=audit.graphs, entries=checks)


def coordinates(t):
    masks, loc = [], []
    for r, pos in enumerate(t["pos"]):
        if not 0 <= pos < 17:
            raise ValueError(f"position {pos} is outside this replay's 17-column capacity")
        name = next(j for j, end in enumerate(t["layout"][0][1:]) if end > r)
        table = t["pages"][name]
        live = [i <= pos for i in range(17)]
        masks.append(live)
        loc.append([[table[i//16], i % 16] if valid else [0, 0]
                    for i, valid in enumerate(live)])
    return torch.tensor(loc, device="cuda"), torch.tensor(masks, device="cuda")


def replay(rows, schedule):
    tasks = []
    comparisons = []
    for (before, after, (page, slot), q, kv, answer), t in zip(rows, schedule["turns"], strict=True):
        loc, valid = coordinates(t)
        assert list(map(list, zip(page.tolist(), slot.tolist()))) == t["writes"]
        assert len({tuple(v) for v in t["writes"]}) == len(t["pos"])
        tasks.append((page, slot, kv, q, loc, valid))
        state = before.clone()
        eager = attention(state, *tasks[-1])
        torch.testing.assert_close(state, after, rtol=0, atol=0, equal_nan=True)
        match = compare(eager, answer.reshape_as(q))
        comparisons.append(dict(mask_count=valid.sum().item(), versus_fa2=match))
    start = rows[0][0]
    audit = Trace()
    fn = torch.compile(attention, backend=audit.backend, dynamic=False, fullgraph=True)
    pool = start.clone()
    outputs = []
    for idx, task in enumerate(tasks):
        y, event = audit.invoke(fn, pool, *task)
        eager = attention(rows[idx][0].clone(), *task)
        assert torch.equal(y, eager)
        torch.testing.assert_close(pool, rows[idx][1], rtol=0, atol=0, equal_nan=True)
        outputs.append(y)
        comparisons[idx].update(event, matches_eager=True)
    # Save the correct output, then discard the 1st write. Use zeros for all
    # never-initialized entries in BOTH controls to avoid a trivial NaN failure.
    prior = torch.nan_to_num(start)
    updated = prior.clone()
    assert torch.equal(attention(updated, *tasks[0]), outputs[0])
    good = attention(updated, *tasks[1])
    stale = attention(prior, *tasks[1])
    assert torch.equal(good, outputs[1])
    damage = [compare(a, b) for a, b in zip(stale, good, strict=True)]
    assert all(m["changed"] == 0 for m in damage[:3]) and damage[3]["changed"] > 0
    page, slot, kv, q, loc, valid = tasks[0]
    tests = [check_schema(put, (start.clone(), page, slot, kv)),
             check_schema(read_pages, (q, rows[0][1].transpose(1, 2), loc, valid))]
    assert all(v == "SUCCESS" for t in tests for v in t.values())
    return dict(records=comparisons, graphs=audit.graphs, discard=damage, opcheck=tests)


@torch.no_grad()
def main():
    if torch.cuda.mem_get_info()[0] < 5 << 30:
        raise RuntimeError("allow 5 GiB of free CUDA memory")
    root = Path(os.environ["Q3"])
    model = Qwen3ForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.bfloat16,
                                            attn_implementation="sdpa").eval().cuda()
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    previous = json.loads((course / "results/model.json").read_text())["schedule"]
    tails, rows, ref, schedule = collect(model, tok)
    same = previous == schedule
    if [t["take"] for t in schedule["turns"]] != [[0, 3], [2, 3]]:
        raise ValueError("expected 1+3 then 3+1 inputs")
    last = endpoint(model, tails, ref)
    layer = replay(rows, schedule)
    print("same schedule", same, "tail", [r["run"] for r in last["records"]])
    print("page update", layer["records"], "discard", layer["discard"])
    save("qwen", dict(gpu=torch.cuda.get_device_name(), model=first.REV, schedule=schedule,
                      same_schedule=same, tail=last, attention=layer))


if __name__ == "__main__":
    main()
