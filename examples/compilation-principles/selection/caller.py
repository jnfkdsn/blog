"""Public client and black-box checks. Contains no allocation or reclamation policy."""
from argparse import ArgumentParser
from importlib import import_module
from random import Random

from interface import Short, Ticket


def require(ok, why):
    if not ok:
        raise AssertionError(why)


class Client:
    def __init__(self, make, capacity):
        self.capacity = capacity
        self.slots = [None] * capacity
        self.session = make(self.slots)
        self.live = {}  # expectations belong to the client, never to the implementation
        self.check()

    def check(self):
        # Updates may relocate records. Freeze the slot bindings only for this
        # read phase, and verify them immediately after each query.
        require(len(self.slots) == self.capacity, "storage resized")
        snapshot = tuple(self.slots)

        def unchanged(query):
            require(len(self.slots) == self.capacity and
                    all(a is b for a, b in zip(snapshot, self.slots)), (query, "modified slots"))

        used = set()
        for batch, (ticket, expected) in self.live.items():
            for i, item in enumerate(expected):
                p = self.session.locate(ticket.handle, i)
                unchanged("locate")
                require(type(p) is int and 0 <= p < self.capacity, (batch, i, "slot", p))
                require(p not in used, (batch, i, "slot already occupied", p))
                used.add(p)
                got = self.slots[p]
                require(type(got) is tuple and all(type(v) is int for v in got)
                        and got == item, (batch, i, "expected", item, "got", got))
        free = self.session.free()
        unchanged("free")
        require(type(free) is int and free == self.capacity - len(used), ("free", free))
        return free

    def request(self, batch, values, bits, verbose=False):
        require(batch not in self.live and len(self.live) <= 1, "invalid client history")
        x, mask = list(values), list(bits)
        expected = [(batch, i, v) for i, (v, a) in enumerate(zip(x, mask, strict=True)) if a]
        m, before = len(expected), self.check()
        ans = self.session.select(batch, x, mask)
        require(x == list(values) and mask == list(bits), (batch, "modified input"))
        accepted = m <= before
        if accepted:
            require(isinstance(ans, Ticket) and type(ans.length) is int and ans.length == m,
                    (batch, "expected Ticket", m, "got", ans))
            self.live[batch] = (ans, expected)
        else:
            require(isinstance(ans, Short) and type(ans.required) is int and ans.required == m,
                    (batch, "expected Short", m, "got", ans))
        x[:] = [999] * len(x)
        mask[:] = [1 - a for a in mask]
        after = self.check()
        if verbose:
            print("batch", batch, "free", before, type(ans).__name__, m, "free", after)
        return accepted

    def release(self, batch, verbose=False):
        self.check()
        ticket, _ = self.live.pop(batch)
        self.session.release(ticket.handle)
        free = self.check()
        if verbose:
            print("release", batch, "free", free)


EXAMPLE = [
    (11, [8, 4, 8], [1, 0, 1]),
    (12, [2, 2, 1], [1, 1, 0]),
    (11,),
    (12, [2, 2, 1], [1, 1, 0]),
    (13, [0], [1]),
    (13,),
    (12,),
]


def example(client):
    for args in EXAMPLE:
        if len(args) == 1:
            client.release(*args, verbose=True)
        else:
            client.request(*args, verbose=True)


def histories(make, seed, count):
    rng = Random(seed)
    for capacity in (0, 1, 2, 3, 5, 8, 17):
        c = Client(make, capacity)
        for batch in range(count):
            n = rng.randrange(2 * capacity + 5)
            x = [rng.randint(-2, 2) for _ in range(n)]
            bits = [rng.randrange(2) for _ in range(n)]
            if not c.request(batch, x, bits) and c.live and rng.randrange(2):
                c.release(next(iter(c.live)))
                c.request(batch, x, bits)
            if len(c.live) == 2 or (c.live and rng.randrange(4) == 0):
                c.release(rng.choice(list(c.live)))
        for batch in list(c.live):
            c.release(batch)
    print("histories passed", seed, count, "requests per capacity, plus retries")


def main():
    parser = ArgumentParser()
    parser.add_argument("--module", default="submission")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        print("capacity 3")
        for request in EXAMPLE:
            print("release" if len(request) == 1 else "select", *request)
        return
    make = import_module(args.module).Session
    if args.seed is None:
        example(Client(make, 3))
        histories(make, 17, 30)
    else:
        histories(make, args.seed, 160)


if __name__ == "__main__":
    main()
