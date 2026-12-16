"""Small single-owner page manager. All page numbers refer to all layers.

No tensors or clocks are hidden here. The caller copies valid slots and confirms
a write only after it has completed. A busy read keeps a physical page alive.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    length: int = 0
    pages: tuple[int, ...] = ()

    def locate(self, i, width):
        if not 0 <= i < self.length:
            raise IndexError(i)
        page, offset = divmod(i, width)
        return self.pages[page], offset


class Pool:
    def __init__(self, capacity, width, order=None):
        if min(capacity, width) < 1:
            raise ValueError("positive dimensions required")
        self.width = width
        self.order = list(range(capacity) if order is None else order)
        if sorted(self.order) != list(range(capacity)):
            raise ValueError("expected a permutation of physical pages")
        self.refs = [0] * capacity
        self.readers = [0] * capacity
        self.tables = {}
        self.pending = {}
        self.leases = {}

    def free(self):
        return [p for p in self.order if not (self.refs[p] or self.readers[p])]

    def current(self, name):
        if name in self.pending:
            raise RuntimeError("finish or abort the pending update")
        return self.tables[name]

    def open(self, name):
        if name in self.tables:
            raise ValueError("duplicate owner")
        self.tables[name] = Table()

    def fork(self, parent, child, length=None):
        old = self.current(parent)
        n = old.length if length is None else length
        if not 0 <= n <= old.length:
            raise ValueError(n)
        self.open(child)
        pages = old.pages[: self.count(n)]
        for p in pages:
            self.refs[p] += 1
        self.tables[child] = Table(n, pages)

    def drop(self, name):
        for p in self.current(name).pages:
            self.refs[p] -= 1
        del self.tables[name]

    def pin(self, name):
        ticket = object()
        snapshot = self.current(name)
        self.leases[ticket] = snapshot
        for p in snapshot.pages:
            self.readers[p] += 1
        return ticket, snapshot

    def complete(self, ticket):
        for p in self.leases.pop(ticket).pages:
            self.readers[p] -= 1

    def count(self, n):
        return (n + self.width - 1) // self.width

    def reserve(self, name, q, copy):
        """Keep the old table published. Call copy(src, dst, valid) if needed."""
        t = self.current(name)
        if q < 1:
            raise ValueError(q)
        used = t.length % self.width
        pages = list(t.pages)
        cow = bool(used and (self.refs[pages[-1]] > 1 or self.readers[pages[-1]]))
        needed = self.count(t.length + q) - len(pages) + int(cow)
        fresh = self.free()[:needed]
        if len(fresh) != needed:
            raise MemoryError((name, needed, len(fresh)))
        if cow:
            if copy is None:
                raise ValueError("copy callback required for a shared tail")
            copy(pages[-1], fresh[0], used)
            pages[-1] = fresh[0]
        for p in fresh:
            self.refs[p] += 1
        new = Table(t.length + q, tuple(pages + fresh[int(cow) :]))
        self.pending[name] = new
        return new

    def finish(self, name, draft, *, abort=False):
        """Caller must have waited for all uses of the draft, even on cancellation."""
        if name not in self.pending or self.pending[name] is not draft:
            raise ValueError("stale completion")
        old = self.tables[name]
        keep, release = (old, draft) if abort else (draft, old)
        for p in set(release.pages) - set(keep.pages):
            self.refs[p] -= 1
        self.tables[name] = keep
        del self.pending[name]

    def move(self, name, logical, copy):
        """Synchronous relocation of one exclusive page to a free frame."""
        old = self.current(name)
        if not 0 <= logical < len(old.pages):
            raise IndexError(logical)
        source = old.pages[logical]
        if self.refs[source] != 1 or self.readers[source]:
            raise RuntimeError("page in use")
        free = self.free()
        if not free:
            raise MemoryError("no destination")
        dest = free[0]
        valid = min(self.width, old.length - logical * self.width)
        copy(source, dest, valid)
        pages = list(old.pages)
        pages[logical] = dest
        self.refs[dest], self.refs[source] = 1, 0
        self.tables[name] = Table(old.length, tuple(pages))
        return source, dest


def descriptor(tables, query_lengths, width):
    """FlashInfer row pointers, page pointers, indices and valid final lengths."""
    qo, kv, indices, last = [0], [0], [], []
    if not tables or width <= 0:
        raise ValueError("expected queries")
    for t, q in zip(tables, query_lengths, strict=True):
        if not (0 < q <= t.length and len(t.pages) == (t.length - 1) // width + 1):
            raise ValueError((t, q))
        qo.append(qo[-1] + q)
        indices.extend(t.pages)
        kv.append(len(indices))
        last.append((t.length - 1) % width + 1)
    return qo, kv, indices, last


def reuse(stored, requested, width, *, same_identity=True, first_row=None):
    """Return common tokens, complete matching pages and safely reusable tokens.

    first_row is the earliest hidden row needed by the caller (zero-based).
    A cache here holds KV only, and a request needs at least one output row.
    """
    if not requested or width < 1:
        raise ValueError("nonempty prompt and positive page size required")
    first = len(requested) - 1 if first_row is None else first_row
    if not 0 <= first < len(requested):
        raise ValueError(first)
    common = 0
    for x, y in zip(stored, requested):
        if x != y:
            break
        common += 1
    pages = common // width if same_identity else 0
    return common, pages, min(pages, first // width) * width
