"""Two PP stages, each a TP pair. Run from the reader directory."""

from argparse import ArgumentParser
from datetime import timedelta
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["GLOO_SOCKET_IFNAME"] = "lo"
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from collectives.order import PLANS
from run import PROMPT
from stage import Stage
from weights import QWEN, SMALL

MODES = ("clean", "swap", "repair")


def initial(c):
    a = PROMPT + [576, 3538, 702, 264, 1378, 7337]
    if c == SMALL:
        a = ([8, 12, 5, 16, 6, 10] * 6)[:33]
    return dict(A=a, B=a[:7], C=[a[0]], D=[a[3]], E=[a[4]])


def plan(t, batch):
    if batch == 0:
        return [(k[0], int(k[2:])) for k in PLANS[t]]
    return [("D", t), ("E", t)]


def ticket(t, b, keys):
    # Fixed generation 0. The receiver checks the instance, not a local slot.
    return [t, b] + [v for req, pos in keys for v in (ord(req), 0, pos)]


def transfer(stage, pp, peer, t, b, spans, tokens, corrupt):
    n = sum(sl.stop - sl.start for _, _, sl in spans)
    keys = [(r, i) for r, i, _ in spans]
    header = torch.tensor(ticket(t, b, keys))
    if pp == 0:
        x = stage.embed(torch.tensor(tokens))
    else:
        x = torch.empty(n // 2, stage.c.width)
        received = torch.empty_like(header)
        dist.recv(received, peer, tag=1)
        assert torch.equal(received, header)
        dist.recv(x, peer, tag=2)
    y = stage.forward(x, spans, corrupt)
    if pp == 0:
        dist.send(header, peer, tag=1)
        dist.send(y.contiguous(), peer, tag=2)
    return y


def execute(stage, pp, peer, mode, fixed):
    stage.reset()
    ids = initial(stage.c)
    prefix = ids["A"][:32] + ids["B"][:6]
    warm = [("A", 0, slice(0, 32)), ("B", 0, slice(32, 38))]
    transfer(stage, pp, peer, -1, 0, warm, prefix, False)
    steps = []
    delivered = []
    peak = 0
    saved = {}
    for t in range(3):
        if t == 2 and mode == "repair":
            keys = plan(1, 0)
            stage.trim(keys)
            # Recompute B:7 and C:0 without issuing a second reply.
            transfer(stage, pp, peer, 1, 2, saved["spans"], saved["tokens"], False)
        pending = []
        for b in range(2):
            keys = plan(t, b)
            spans = [(r, i, slice(j, j + 1)) for j, (r, i) in enumerate(keys)]
            tokens = [ids[r][i] for r, i in keys] if pp == 0 else []
            if t == 1 and b == 0:
                saved = dict(spans=spans, tokens=tokens)
            start = len(stage.calls)
            y = transfer(
                stage,
                pp,
                peer,
                t,
                b,
                spans,
                tokens,
                mode != "clean" and t == 1 and b == 0,
            )
            header = torch.tensor(ticket(t, b, keys))
            msg = torch.empty(len(header) + 2, dtype=torch.long)
            if pp == 1:
                msg = torch.cat((header, stage.choose(y)))
            # Post both batches before waiting. Keep the storage alive.
            op = dist.isend if pp else dist.irecv
            work = op(msg, peer, tag=3 + b)
            lengths = {r: len(x) for r, x in stage.hist[stage.layers.start].items()}
            assert all(
                {r: len(x) for r, x in bank.items()} == lengths
                for bank in stage.hist.values()
            )
            event = dict(
                seq=[start, len(stage.calls)],
                ops=stage.calls[start:],
                ticket=header.tolist(),
                inputs=tokens,
                lengths=lengths,
                tensors=stage.trace,
            )
            pending.append((work, msg, keys, event))
            peak = max(peak, len(pending))
        for work, msg, keys, event in pending:
            work.wait()
            assert msg[:-2].tolist() == event["ticket"]
            event["selected"] = msg[-2:].tolist()
            steps.append(event)
            if pp == 0:
                forced = (
                    fixed[len(steps) - 1]["selected"] if fixed else event["selected"]
                )
                # Cancel A after dispatch. Drain its reply but never publish it.
                for (r, i), token in zip(keys, forced, strict=True):
                    if r == "A":
                        continue
                    assert len(ids[r]) == i + 1
                    ids[r].append(token)
                    if not fixed:
                        delivered.append([r, i + 1, token])
    return dict(
        steps=steps,
        peak_pending=peak,
        delivered=delivered,
        weights=sum(w.nbytes for w in stage.w.values()),
        kv=sum(x.nbytes for bank in stage.hist.values() for x in bank.values()),
    )


@torch.no_grad()
def worker(rank, world, model, layout, out, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=url,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=90),
    )
    try:
        grid = [[0, 1], [2, 3]] if layout == "adjacent" else [[0, 2], [1, 3]]
        groups = [dist.new_group(row, timeout=timedelta(seconds=90)) for row in grid]
        pp = int(rank in grid[1])
        lane = grid[pp].index(rank)
        stage = Stage(QWEN if model else SMALL, model, pp, lane, groups[pp])
        records = {}
        for mode in MODES:
            fixed = records["clean"]["steps"] if records else None
            records[mode] = execute(stage, pp, grid[1 - pp][lane], mode, fixed)
        torch.save(dict(rank=rank, records=records), out / f"stage{pp}-{lane}.pt")
    finally:
        dist.destroy_process_group()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--layout", choices=["adjacent", "striped"], default="adjacent")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.out) as tmp:
        url = (Path(tmp) / "store").resolve().as_uri()
        mp.spawn(worker, args=(4, args.model, args.layout, args.out, url), nprocs=4)
    from audit import compare

    compare(args.out, args.model)


if __name__ == "__main__":
    main()
