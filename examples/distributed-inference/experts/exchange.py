"""Three CPU processes, one dispatch per distinct (row, destination rank)."""
import argparse
import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cases import apply, next_gate, oracle, prepare


def exchange(x, send, recv):
    out = x.new_empty((sum(recv), *x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), recv, send)
    return out


def dispatch(data, layout, step, version, padded=False, instruction=None):
    x = data["x"]
    picks, alpha = instruction or (data["picks"], data["alpha"])
    k = picks.size(1)
    owners = {e: (b, s) for b, group in enumerate(layout) for s, e in enumerate(group)}
    packets = [[] for _ in layout]
    for i, row in enumerate(picks.tolist()):
        for b in sorted({owners[e][0] for e in row}):
            # A coordinate j is retained even when the j-th pick goes to another rank.
            tags, coeff = [], []
            for j, e in enumerate(row):
                here, slot = owners[e]
                tags.extend([e, slot] if b == here else [-1, -1])
                coeff.append(float(alpha[i, j]) if b == here else 0.)
            packets[b].append(([version, step, *data["keys"][i], i, *tags], coeff, x[i]))
    actual = [len(group) for group in packets]
    if padded:
        for group in packets:
            assert len(group) <= 2
            group.extend([([-1]*(6+2*k), [0.]*k, x.new_zeros(x.size(1)))] * (2-len(group)))
    send = [len(group) for group in packets]
    recv = ([2]*3 if padded else exchange(torch.tensor(send), [1]*3, [1]*3).tolist())
    flat = sum(packets, [])
    tags = torch.tensor([p[0] for p in flat], dtype=torch.long).reshape(-1, 6+2*k)
    weights = torch.tensor([p[1] for p in flat], dtype=x.dtype).reshape(-1, k)
    values = torch.stack([p[2] for p in flat]) if flat else x.new_empty(0, x.size(1))
    received = [exchange(t, send, recv) for t in (tags, weights, values)]
    return dict(actual=actual, send=send, recv=recv, tags=tags, received=received,
                picks=picks, alpha=alpha, step=step, version=version, rows=len(x))


def evaluate(owned, received, bank, version, step):
    # No global route table at this boundary.
    tags, weights, x = received
    out = torch.zeros_like(x)
    expanded = []
    for i, header in enumerate(tags.tolist()):
        if header[0] == -1:
            assert header == [-1]*len(header)
            continue
        assert header[:2] == [version, step]
        for j, (e, slot) in enumerate(zip(header[6::2], header[7::2])):
            if e == -1:
                assert slot == -1 and weights[i, j] == 0
                continue
            assert 0 <= slot < len(owned) and owned[slot] == e
            expanded.append([slot, i, j])
    for slot, i, j in sorted(expanded):
        out[i] += weights[i, j] * apply(bank[slot], x[i])
    return out, sorted(expanded)


def reversed_segments(counts):
    indices = []
    for n in counts:
        start = len(indices)
        indices.extend(reversed(range(start, start+n)))
    return indices


def complete(h, owned, bank):
    tags, weights, x = h["received"]
    partial, work = evaluate(owned, h["received"], bank, h["version"], h["step"])
    order = reversed_segments(h["recv"])
    header = exchange(tags[order, :6], h["recv"], h["send"])
    returned = exchange(partial[order], h["recv"], h["send"])
    expected = h["tags"][reversed_segments(h["send"]), :6]
    assert torch.equal(header, expected)
    live = header[:, 0] != -1
    result = x.new_zeros(h["rows"], x.size(1))
    result.index_add_(0, header[live, 5], returned[live])
    # Discarding the ticket silently assumes each segment is still in input order.
    wrong = torch.zeros_like(result)
    old = h["tags"][:, :6]
    wrong.index_add_(0, old[old[:, 0] != -1, 5], returned[old[:, 0] != -1])
    h.update(work=work, back=header, partial=partial, returned=returned, out=result, wrong=wrong)
    return h


def relocate(rank, old):
    # Transfer E2 and E4. Old inputs remain valid until the older batch is consumed.
    if rank == 0:
        return old, 0
    peer = 3 - rank
    stack = []
    for t in old[0]:
        dst = torch.empty_like(t)
        ops = [dist.irecv(dst, peer), dist.isend(t, peer)]
        for op in ops:
            op.wait()
        stack.append(dst)
    return [tuple(stack), old[1]], sum(t.nbytes for t in stack)


def worker(rank, url, path, real):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=3,
                            timeout=timedelta(seconds=90))
    try:
        data = torch.load(path / f"input{rank}.pt", weights_only=True)
        old, bank = data["layout"], data["bank"]
        def run(step, **kwargs):
            return complete(dispatch(data, old, step, 0, **kwargs), old[rank], bank)
        records = {"base": run(0), "padded": run(1, padded=True)}
        moved = 0
        if real:
            # Add the precomputed local branch only after the distributed reduction.
            for h in records.values():
                h["full"] = data["side"] + h["out"]
            # E11's wire coefficients belong to different source ranks.
            h = records["base"]
            tags, weights, values = h["received"]
            bad = weights.clone()
            if rank == 2:
                assert tags[:, 10].tolist() == [11, 11]
                bad[:, 2] = weights[:, 2].flip(0)
            partial, _ = evaluate(old[rank], [tags, bad, values], bank, 0, 0)
            back = exchange(partial, h["recv"], h["send"])
            h["crossed"] = torch.zeros_like(data["x"]).index_add_(0, h["tags"][:, 5], back)
        else:
            ids = data["picks"].clone()
            if rank == 0:
                ids[1] = ids[1].flip(0)
            records["flip"] = run(2, instruction=(ids, data["alpha"]))
            for step, field in enumerate(["out", "wrong"], 3):
                choices = next_gate(records["base"][field])
                incoming = dict(data, x=records["base"][field])
                handle = dispatch(incoming, old, step, 0, instruction=(choices, data["alpha"]))
                records["next_" + field] = complete(handle, old[rank], bank)
            pending = dispatch(data, old, 5, 0)
            fresh, moved = relocate(rank, bank)
            new = [[0, 1], [4, 3], [2, 5]]
            records["new"] = complete(dispatch(data, new, 6, 1), new[rank], fresh)
            records["late"] = complete(pending, old[rank], bank)
            # Intentionally ignore the epoch and logical ID of the old packets.
            stale = evaluate(old[rank], pending["received"], fresh, 0, 5)[0]
            records["late"]["slot_error"] = (stale-pending["partial"]).abs().amax().item()
            half = [(u, v0) for (u, v), (_, v0) in zip(fresh, bank)]
            incomplete = evaluate(new[rank], records["new"]["received"], half, 1, 6)[0]
            records["new"]["scale_error"] = (incomplete-records["new"]["partial"]).abs().amax().item()
        torch.save(dict(rounds=records, move_bytes=moved), path / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def errors(actual, target):
    return ((actual-target).norm(dim=1)/target.norm(dim=1).clamp_min(1.e-12)).tolist()


def compare(path):
    truth = torch.load(path / "oracle.pt", weights_only=True)
    ranks = [torch.load(path / f"rank{r}.pt", weights_only=True) for r in range(3)]
    report = dict(torch=str(torch.__version__), keys=truth["keys"], origin=truth["origin"],
                  hidden=truth["x"].size(1), transfer=[r["move_bytes"] for r in ranks], runs={})
    for name in ranks[0]["rounds"]:
        group = [r["rounds"][name] for r in ranks]
        def stack(key):
            return torch.cat([h[key] for h in group])
        ids, alpha = stack("picks"), stack("alpha")
        inputs = truth["x"]
        if name.startswith("next_"):
            inputs = torch.cat([r["rounds"]["base"][name[5:]] for r in ranks])
            assert torch.equal(ids, next_gate(inputs))
        ref = (oracle(inputs, ids, alpha, truth["bank"]) if name.startswith(("flip", "next_"))
               else truth["reference"])
        result = stack("out")
        full = stack("full") if "full" in group[0] else result
        assert torch.equal(full, result+truth["side"])
        err = errors(result, ref)
        assert max(err) < 2.e-6
        sent = [h["actual"] for h in group]
        assert [h["recv"] for h in group] == list(map(list, zip(*[h["send"] for h in group])))
        report["runs"][name] = dict(
            step=group[0]["step"], version=group[0]["version"], ids=ids.tolist(),
            alpha=alpha.tolist(), sent=sent, splits=[h["send"] for h in group],
            received=[h["received"][0].tolist() for h in group],
            work=[h["work"] for h in group], back=[h["back"].tolist() for h in group],
            relative=err, wrong=errors(stack("wrong"), ref),
            crossed=errors(stack("crossed"), ref) if "crossed" in group[0] else [],
            after_side=errors(full, ref+truth["side"]),
            scale_error=[h.get("scale_error", 0) for h in group],
            first=result[:, 0].tolist(), slot_error=[h.get("slot_error", 0) for h in group])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--qwen", nargs=2, type=Path, metavar=("LANGUAGE_EXPERTS", "CACHE"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    prepare(args.out, args.qwen)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=((Path(tmp) / "group").as_uri(), args.out, bool(args.qwen)), nprocs=3)
    result = compare(args.out)
    (args.out / "exchange.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    for name, values in result["runs"].items():
        print(name, "destination tasks", list(map(len, values["work"])), "relative", values["relative"])
