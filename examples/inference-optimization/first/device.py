"""Two eager turns. Run with Q3 and XFER set as described in ../README.md."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import flashinfer
import torch
from tokenizers import Tokenizer
import transformers
from transformers import Qwen3ForCausalLM

sys.path.insert(0, str(Path(os.environ["XFER"]).resolve().parent))
from engine.device_pages import Batch, Store, append
from engine.qwen3 import Forward

REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
PROMPT = {
    "A": "The first few days of the week are Monday, Tuesday, Wednesday, Thursday",
    "B": "Please answer in one word only. Which city is the capital of France? Answer:",
    "C": "Once upon a",
}
ORDER = [2, 0, 1]
SEEDS = {"A": 7, "B": 23, "C": 5}
OUT = Path(os.getenv("TRACE_OUT", "runs"))
INSPECT = "--inspect" in sys.argv
nvtx = torch.cuda.nvtx.range


def sample(logits, draws):
    # The two FP32 cuts actually compared on the device. Equality goes right.
    scores, ids = logits.float().topk(3)
    weights = scores.softmax(-1)
    cuts = weights.cumsum(-1)[:, :2]
    rank = (cuts <= draws[:, None]).sum(-1, keepdim=True)
    return ids.gather(1, rank).flatten(), ids, weights, cuts


def boundary_probe(session):
    """Replay B's actual logits at adjacent FP32 draws, outside the service trace."""
    logits = session.logits[0][1:2]
    cut = session.records[0][-1][1, 1]
    draws = (torch.nextafter(cut, cut.new_tensor(0.)), cut,
             torch.nextafter(cut, cut.new_tensor(1.)))
    results = []
    for u in draws:
        picked, _, _, cuts = sample(logits, u.reshape(1))
        assert torch.equal(cuts[0], session.records[0][-1][1])
        results.append([u.item(), picked.item()])
    return results


class Marked(Batch):
    def plan(self):
        if not INSPECT:
            return super().plan()
        with nvtx("plan"):
            super().plan()

    def __call__(self, i, q, k, v):
        if i:
            return super().__call__(i, q, k, v)
        layer = self.store.kv[i]
        with nvtx("L0.write"):
            self.write(layer, k, v)
        with nvtx("L0.read"):
            y = self.read(layer, q)
        return y.reshape(len(y), -1)


def describe(x):
    return dict(shape=list(x.shape), stride=list(x.stride()), offset=x.storage_offset(),
                element=x.element_size(), bytes=x.untyped_storage().nbytes())


def storage_record(net, store, arena):
    k = store.kv[0, 2, 0, 15]
    g = store.kv[0, [2], 0, 15]
    old = arena[0]
    independent = old.clone()
    weight = net.lm_head.weight

    def same(a, b):
        return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()

    return dict(pool=describe(store.kv), k=describe(k), arena=describe(arena),
                ids=describe(old), pos=describe(arena[1:]), weight=describe(weight),
                tied=same(net.model.embed_tokens.weight, weight),
                basic=same(store.kv, k), advanced=same(store.kv, g),
                clone=same(old, independent), two_rows=same(old, arena[1:]),
                row_byte_delta=arena[1:].data_ptr() - old.data_ptr(),
                k_byte_delta=k.data_ptr() - store.kv.data_ptr())


def save(name, record):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".json")).open("x") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


class Session:
    def __init__(self, net, tok, tokens, order=ORDER):
        self.net, self.tok = net, tok
        self.ids = {n: seq[:] for n, seq in tokens.items()}
        self.store = Store(net, order)
        self.pool = self.store.pool
        self.work = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
        self.arena = torch.empty((2, 4), dtype=torch.long, device="cuda")
        self.host = torch.empty(2, dtype=torch.long, pin_memory=True)
        self.send = torch.cuda.Stream()
        self.rng = {n: random.Random(seed) for n, seed in SEEDS.items()}
        self.records = []
        self.logits = []
        self.snapshots = []
        # A is generating. B matches 14 stored tokens. Transfer ownership
        # of that prefix before admitting B. A prefix lookup is not timed.
        self.pool.open("A")
        self.pool.open("prefix")
        a = append(net, self.store, self.work, ["A"], [self.ids["A"]])
        self.ids["A"].append(a.argmax(-1).item())
        append(net, self.store, self.work, ["prefix"], [self.ids["B"][:14]], projection="none")
        self.pool.fork("prefix", "B")
        self.pool.drop("prefix")
        self.start = self.ids["A"][-1]
        self.host.zero_()
        torch.cuda.synchronize()

    def turn(self, names, *, check=False, stale=False):
        tables, segments, inputs = [], [], {}
        with nvtx("prepare"):
            for name in names:
                prefix = self.pool.current(name).length
                seq = self.ids[name]
                inputs[name] = seq[:]
                tables.append(self.pool.reserve(name, len(seq)-prefix, self.store.copy))
                g = SimpleNamespace(ids=torch.tensor([seq], device="cuda"))
                segments.append((g, prefix, len(seq)))
            batch = Marked(self.store, segments, tables, self.work, direct=True)
            f = Forward(segments, (0, 3) if stale else "last", paged=batch)
            assert len(f.ids) == self.arena.size(1)
            # Two different views of one allocation. Keep the allocation
            # alive across turns. Only their current contents are inputs.
            self.arena[0].copy_(f.ids)
            self.arena[1].copy_(f.pos[0])
            f.ids, f.pos = self.arena[0], self.arena[1:]
            draws = torch.tensor([self.rng[n].random() for n in names], dtype=torch.float32, device="cuda")
        with nvtx("forward"):
            logits = f(self.net)
        with nvtx("sample"):
            picked, short, prob, cuts = sample(logits, draws)
            ready = torch.cuda.current_stream().record_event()
        # No reuse of the source, pinned destination or page pool while in flight.
        with nvtx("return"), torch.cuda.stream(self.send):
            self.send.wait_event(ready)
            self.host.copy_(picked, non_blocking=True)
            copied = self.send.record_event()
        with nvtx("receive"):
            copied.synchronize()
            delivered = self.host.tolist()
            for name, table, token in zip(names, tables, delivered, strict=True):
                self.pool.finish(name, table)
                self.ids[name].append(token)
        # Read metadata after *both* turns on the profile path. Save no
        # incidental stream addresses. Views are deliberately kept alive.
        self.records.append((names, inputs, tables, batch, f, draws, delivered, short, prob, cuts))
        self.logits.append(logits)
        if check:
            with nvtx("snapshot"):
                self.snapshots.append((self.store.kv.clone(), self.arena.clone()))

    def play(self, *, audit=False, fault=None, reverse=False):
        with nvtx("turn1"):
            self.turn("AB", check=audit)
        with nvtx("switch"):
            self.pool.drop("B")
            self.pool.open("C")
            if fault == "live":
                # A:15 is still live. Overwrite after producing its logits.
                self.store.kv[:, 2, :, 15].copy_(self.store.kv[:, 0, :, 15])
            elif fault == "unused":
                self.store.kv[:, 0, :, 3:].fill_(float("nan"))
        with nvtx("turn2"):
            self.turn("AC" if reverse else "CA", check=audit, stale=fault=="take")
        torch.cuda.synchronize()
        return self

    def report(self):
        turns = []
        for names, inputs, tables, batch, f, draws, delivered, short, prob, cuts in self.records:
            rows = [t.locate(i, 16) for t, (_, start, end) in zip(tables, f.segments)
                    for i in range(start, end)]
            assert rows == list(zip(*[x.tolist() for x in batch.where]))
            ids = [x for g, start, end in f.segments for x in g.ids[0, start:end].tolist()]
            pos = [x for _, start, end in f.segments for x in range(start, end)]
            turns.append(dict(names=names, inputs=inputs, ids=ids, pos=pos,
                              pages=[t.pages for t in tables], writes=rows,
                              layout=[x.tolist() for x in batch.args], take=f.take.tolist(),
                              draws=draws.tolist(), top3=short.tolist(), p=prob.tolist(),
                              cuts=cuts.tolist(),
                              delivered=delivered, text=[self.tok.decode([x]) for x in delivered],
                              **{"ids_view_after_second": f.ids.tolist()}))
        return dict(seed_greedy=self.start, turns=turns)


def distance(x, y):
    p, q = x.double().softmax(-1), y.double().softmax(-1)
    return dict(tv=((p-q).abs().sum()/2).item(), linf=(x-y).abs().max().item(),
                top=[x.argmax().item(), y.argmax().item()], changed=int((x != y).sum()))


def alone(s):
    # Rebuild each request on its own, with consecutive physical pages and
    # its original chunk boundaries. Project EVERY new row, not just the last.
    results = {}
    for n, start in [("A", 15), ("B", 14), ("C", 0)]:
        single = Store(s.net, [0, 1])
        single.pool.open(n)
        if start:
            append(s.net, single, s.work, [n], [s.ids[n][:start]], projection="none")
        for step, (names, inputs, tables, *_) in enumerate(s.records):
            if n not in names:
                continue
            j = names.index(n)
            t = tables[j]
            x = append(s.net, single, s.work, [n], [inputs[n]], projection="all")
            kv, _ = s.snapshots[step]
            changed = []
            for pos in range(t.length):
                p, off = t.locate(pos, 16)
                actual = kv[:, p, :, off]
                gold = single.kv[:, pos//16, :, pos%16]
                if not torch.isfinite(actual).all() or not torch.isfinite(gold).all():
                    raise ValueError("invalid state")
                if not torch.equal(actual, gold):
                    changed.append(pos)
            results[str(step+1)+n] = dict(output=distance(s.logits[step][j], x[-1]),
                                         changed_positions=changed, rows=len(x))
    return results


def verify(s):
    # Full, unpaged HF forward from each prompt, never from the recorded pages.
    result = []
    for step, record in enumerate(s.records):
        names, inputs, tables, batch, f, draws, delivered, *_ = record
        kv, arena = s.snapshots[step]
        assert arena.tolist() == [s.report()["turns"][step][k] for k in ("ids", "pos")]
        for row, (n, t) in enumerate(zip(names, tables)):
            ids = torch.tensor([inputs[n]], device="cuda")
            out = s.net(ids, use_cache=True, logits_to_keep=1)
            expected = out.logits[0, -1]
            diff = distance(s.logits[step][row], expected)
            diff.update(name=n, turn=step+1, slots=[])
            reference_token = sample(expected[None], draws[row:row+1])[0].item()
            diff["sample_reference"] = reference_token
            top = expected.float().topk(3)
            diff["reference_top3"] = top.indices.tolist()
            diff["reference_p"] = top.values.softmax(-1).tolist()
            # One value per logical position, maximum over both K,V, 28 layers,
            # eight heads and 128 components. Normalize each K,V vector separately.
            cache = torch.stack([torch.stack((k[0], v[0]), dim=0)
                                 for k, v in out.past_key_values]).transpose(2, 3)
            assert cache.shape == (28, 2, t.length, 8, 128)
            for i in range(t.length):
                page, slot = t.locate(i, 16)
                x = kv[:, page, :, slot].float()
                y = cache[:, :, i].float()
                err = (x-y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-6)
                diff["slots"].append(float(err.max()))
                if float(err.max()) > diff.get("worst", {}).get("rel", -1):
                    at = tuple(int(a) for a in torch.unravel_index(err.argmax(), err.shape))
                    diff["worst"] = dict(pos=i, layer=at[0], kv=at[1], head=at[2],
                                         ref_norm=float(y[at].norm()), rel=float(err.max()),
                                         delta=float((x[at]-y[at]).norm()))
            print(step+1, n, diff["tv"], diff["top"], diff["sample_reference"], delivered[row], max(diff["slots"]), flush=True)
            assert torch.isfinite(cache).all() and torch.isfinite(s.logits[step][row]).all()
            result.append(diff)
    return result


def state_delta(s, other):
    # Compare decoded histories. AC and CA allocate different physical pages!
    changed = []
    for name in sorted(s.pool.tables):
        t, u = s.pool.current(name), other.pool.current(name)
        assert t.length == u.length
        for i in range(t.length):
            p, j = t.locate(i, 16)
            q, k = u.locate(i, 16)
            if not torch.equal(s.store.kv[:, p, :, j], other.store.kv[:, q, :, k]):
                changed.append([name, i])
    return changed


def compare(s, other):
    # Align by request, never by row across different schedules.
    delta = {}
    for i, first in enumerate(s.records):
        for j, n in enumerate(first[0]):
            k = other.records[i][0].index(n)
            delta[str(i+1)+n] = distance(s.logits[i][j], other.logits[i][k])
    return delta


@torch.inference_mode()
def main(profile, inspect=False):
    if torch.cuda.mem_get_info()[0] < 5 << 30:
        raise RuntimeError("allow 5 GiB of free CUDA memory before loading")
    root = Path(os.environ["Q3"])
    net = Qwen3ForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.bfloat16,
                                           attn_implementation="sdpa").eval().cuda()
    assert net.config.head_dim == 128 and len(net.model.layers) == 28
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = {n: tok.encode(text).ids for n, text in PROMPT.items()}
    assert list(map(len, ids.values())) == [15, 17, 3]
    # Exact Python scope for the marked modules, not GPU execution intervals.
    def mark(module, label):
        def enter(*args):
            torch.cuda.nvtx.range_push(label)

        def leave(*args):
            torch.cuda.nvtx.range_pop()

        module.register_forward_pre_hook(enter)
        module.register_forward_hook(leave)

    mark(net.model.layers[0].self_attn.q_proj, "L0.Q")
    mark(net.lm_head, "vocab")
    if inspect:
        mark(net.model.embed_tokens, "embedding")
        mark(net.model.rotary_emb, "rotary")
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        warm = Session(net, tok, ids).play()
        del warm
        s = Session(net, tok, ids)
        if profile:
            torch.cuda.cudart().cudaProfilerStart()
            with nvtx("service"):
                s.play(audit=inspect)
            torch.cuda.cudart().cudaProfilerStop()
            save("profile", s.report())
            return
        s.play(audit=True)
        check = verify(s)
        controls = {"boundary_B": boundary_probe(s)}
        for kind in ["unused", "live", "reverse", "take", "remap"]:
            other = Session(net, tok, ids, [1, 2, 0] if kind=="remap" else ORDER)
            other.play(fault=kind, reverse=kind=="reverse")
            controls[kind] = compare(s, other)
            second = other.report()["turns"][1]
            if kind == "reverse":
                controls["reverse_turn"] = second
            controls[kind+"_out"] = second["delivered"]
            controls[kind+"_take"] = other.records[1][4].take.tolist()
            controls[kind+"_layout"] = second["layout"]
            controls[kind+"_changed_slots"] = state_delta(s, other)
        save("model", dict(torch=str(torch.__version__), transformers=transformers.__version__,
                           cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                           flashinfer=flashinfer.__version__, revision=REV, prompts=PROMPT,
                           tokens=ids, schedule=s.report(), storage=storage_record(net, s.store, s.arena),
                           verification=check, isolated=alone(s), controls=controls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--inspect", action="store_true",
                        help="profile with embedding, rotary and extra snapshot reads")
    args = parser.parse_args()
    main(args.profile or args.inspect, args.inspect)
