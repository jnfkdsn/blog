"""One serialized cache, fixed model and isolation domain, keys in whole pages."""

from dataclasses import dataclass, field

from engine.pages import Pool


@dataclass
class Node:
    edge: tuple = ()
    terminal: str | None = None
    children: dict = field(default_factory=dict)
    source: str | None = None  # one cached table with this entire prefix

    def refresh(self):
        self.source = self.terminal
        if self.source is None and self.children:
            self.source = next(iter(self.children.values())).source


def common(blocks, start, edge):
    k = 0
    while k < len(edge) and start + k < len(blocks) and blocks[start + k] == edge[k]:
        k += 1
    return k


def lookup(root, blocks):
    """Return a source table and usable count in pages, including partial edges."""
    i, node = 0, root
    while i < len(blocks):
        child = node.children.get(blocks[i])
        if child is None:
            break
        k = common(blocks, i, child.edge)
        node, i = child, i + k
        if k < len(child.edge):
            break
    return (node.source if i else None), i


def insert(node, blocks, name, i=0):
    if i == len(blocks):
        if node.terminal is not None:
            raise ValueError("already cached")
        node.terminal = name
    else:
        first = blocks[i]
        child = node.children.get(first)
        if child is None:
            node.children[first] = Node(blocks[i:], name, source=name)
        else:
            k = common(blocks, i, child.edge)
            if k < len(child.edge):
                mid = Node(child.edge[:k])
                child.edge = child.edge[k:]
                mid.children[child.edge[0]] = child
                node.children[first] = child = mid
            insert(child, blocks, name, i + k)
    node.refresh()


def remove(node, blocks, i=0):
    if i == len(blocks):
        if node.terminal is None:
            raise KeyError(blocks)
        name, node.terminal = node.terminal, None
    else:
        first = blocks[i]
        child = node.children[first]
        if common(blocks, i, child.edge) != len(child.edge):
            raise KeyError(blocks)
        name = remove(child, blocks, i + len(child.edge))
        if child.terminal is None:
            if not child.children:
                del node.children[first]
            elif len(child.children) == 1:
                last = next(iter(child.children.values()))
                last.edge = child.edge + last.edge
                node.children[first] = last
    node.refresh()
    return name


class Index:
    def __init__(self, capacity, width):
        self.root = Node()
        self.pool = Pool(capacity, width)
        self.data = [None] * capacity

    def share(self, name, blocks):
        source, k = lookup(self.root, blocks)
        if k:
            self.pool.fork(source, name, k * self.pool.width)
        else:
            self.pool.open(name)
        return k

    def save(self, name, blocks):
        # After the missing whole pages have been computed, publish one table.
        if not blocks or any(len(x) != self.pool.width for x in blocks):
            raise ValueError("need full pages")
        pool = self.pool
        k = self.share(name, blocks)
        try:
            if k < len(blocks):
                t = pool.reserve(name, (len(blocks) - k) * pool.width, None)
                for p, block in zip(t.pages[k:], blocks[k:], strict=True):
                    self.data[p] = block  # markers only, not a model computation
                pool.finish(name, t)
            insert(self.root, blocks, name)
        except (MemoryError, ValueError):
            pool.drop(name)
            raise

    def forget(self, blocks):
        self.pool.drop(remove(self.root, blocks))

    def read(self, who):
        return tuple(self.data[p] for p in self.pool.current(who).pages)


if __name__ == "__main__":
    a = ((4, 7), (2, 9), (5, 8))
    b = ((4, 7), (3, 9), (5, 8))
    c = ((4, 7), (2, 9), (5, 0))
    idx = Index(5, 2)
    for n, path in (("A", a), ("B", b)):
        idx.save(n, path)
        print(n, idx.pool.current(n).pages, "free", idx.pool.free())
    print("C before removal", idx.share("C", c), idx.read("C"))
    print("one more token matches", c[2][0] == a[2][0])
    idx.forget(a)
    print("C still owns", idx.read("C"), "free", idx.pool.free())
    print("D after removal", idx.share("D", c), idx.read("D"))
    idx.pool.drop("C")
    print("C exits, free", idx.pool.free())
    idx.pool.drop("D")
    idx.forget(b)
    assert len(idx.pool.free()) == 5
