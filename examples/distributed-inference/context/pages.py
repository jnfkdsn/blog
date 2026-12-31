"""One request, two position owners, four local slots per physical page."""

import torch
from partial import by_head, exchange

PAGE = 4
TABLE = [[2, 0, 3, 1], [1, 3, 0, 2]]


def address(position):
    rank = position % 2
    page, offset = divmod(position // 2, PAGE)
    return rank, TABLE[rank][page], offset


class Pages:
    def __init__(self, rank, src, corrupt):
        self.rank = rank
        n = len(src[0])
        _, h, _, d = src[0].shape
        self.n = [n] * len(src)
        self.pool = src[0].new_full((len(src), 4, PAGE, 2 * h, 2, d), float("nan"))
        self.sent = 0
        for i, x in enumerate(src):
            # Group by destination. Concatenate incoming shards in head order.
            chunks = [x[r::2] for r in range(2)]
            self.sent += chunks[1 - rank].nbytes
            a, b = exchange(chunks, [len(chunks[rank])] * 2)
            for j, (lo, hi) in enumerate(zip(a, b, strict=True)):
                pos = 2 * j + rank
                self.put(i, pos, torch.cat([lo, hi]))
        if corrupt and rank == 0:
            # Keep metadata and length. Substitute position 2 for 0 in layer 0 only.
            self.put(0, 0, self.get(0, 2))
        self.writes = []
        self.traffic = []

    def get(self, i, t):
        owner, page, slot = address(t)
        assert owner == self.rank
        return self.pool[i, page, slot]

    def put(self, i, t, x):
        self.get(i, t).copy_(x)

    def ordered(self, i):
        return torch.stack([self.get(i, t) for t in range(self.rank, self.n[i], 2)])

    def append(self, i, q, new, pos):
        t = int(pos.item())
        assert self.n[i] == t and len(new) == len(q) == 1
        owner, page, slot = address(t)
        # Only the destination gets two head halves. Source order defines the heads.
        blocks = [new if r == owner else new[:0] for r in range(2)]
        ledger = []
        recv = exchange(blocks, [int(self.rank == owner)] * 2, ledger)
        if self.rank == owner:
            self.put(i, t, torch.cat(recv, 1)[0])
            self.writes.append([t, i, page, slot])
        self.n[i] += 1
        local = self.ordered(i)
        assert torch.isfinite(local).all()
        row = dict(position=t, layer=i, new_kv=ledger[0][0], ordered=local.nbytes)
        out, _ = by_head(q, local, torch.ones((1, len(local)), dtype=torch.bool), row)
        self.traffic.append(row)
        return out.flatten(1), local
