"""Single submitting thread, two live requests, one verified linear shape.

Snapshots are immutable f32 bytes. The two replica tables belong to this context
and this program. No address, generation number or digest stands in for equality.
"""
from dataclasses import dataclass
from runtime.host import Buffer
from .partition import Region, schedule, transfer_cost


@dataclass(frozen=True)
class Snapshot:
    generation: int
    w: bytes
    bias: bytes


class Service:
    def __init__(self, device, cpu):
        self.dev, self.cpu = device, cpu
        self.shape = Region(8,3,5,("Y",))
        self.active = None
        self.pending = {}
        self.copies = {}  # (role, bytes) -> device handle with upload event
        self.uploaded = self.peak = 0

    @staticmethod
    def keys(snap):
        return (("W",snap.w), ("b",snap.bias))

    def publish(self, w, b):
        # Materialize both before publishing either. Numbering is internal.
        if w is None or b is None:
            raise ValueError("missing parameter")
        epoch = 7 if self.active is None else self.active.generation + 1
        self.active = Snapshot(epoch, bytes(Buffer([3,5],w).data), bytes(Buffer([5],b).data))
        self.collect()

    def collect(self):
        # Active permits future reuse. Pending includes post kernels not submitted yet.
        keep = set(self.keys(self.active))
        for snap, _ in self.pending.values():
            keep.update(self.keys(snap))
        for key in self.copies.keys() - keep:
            self.dev.release(self.copies.pop(key))
            print("retire", key[0], len(key[1]))

    def quote(self, snap):
        cost = schedule(self.shape,"cuda")["score"]
        for key in self.keys(snap):
            if key in self.copies:
                cost -= transfer_cost(len(key[1]))
        return cost

    def begin(self, ticket, x, *, seed=False):
        if self.active is None or ticket in self.pending or len(self.pending) >= 2:
            raise ValueError("publish first, use a fresh ticket and at most two live calls")
        snap = self.active
        if x is None:
            raise ValueError("missing X")
        raw = bytes(Buffer([8,3],x).data)
        score = self.quote(snap)
        if not seed and score >= schedule(self.shape,"cpu")["score"]:
            print(ticket, snap.generation, "gpu estimate", score, "cpu")
            return self.cpu(raw,snap)
        missing = []
        for key in self.keys(snap):
            if key not in self.copies:
                self.copies[key] = self.dev.upload(key[1])
                self.uploaded += len(key[1])
                missing.append(key[0])
        resident = sum(len(k[1]) for k in self.copies)
        self.peak = max(self.peak,resident)
        print(ticket, snap.generation, "gpu estimate", score, "forced" if seed else "selected",
              "upload", "+".join(missing) or "-", "parameter bytes", resident)
        work = self.dev.dot(raw,self.copies["W",snap.w])
        self.pending[ticket] = snap, work
        return None

    def finish(self, ticket):
        snap, work = self.pending[ticket]
        y = self.dev.post(work,self.copies["b",snap.bias])
        print("done",ticket,snap.generation)
        del self.pending[ticket]  # post returned only after the completion event
        self.collect()
        return y
