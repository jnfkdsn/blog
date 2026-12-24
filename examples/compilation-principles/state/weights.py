"""One compiled layer, two parameter contents. No numerical libraries needed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "graphs"))
from layer import A, BIAS, W, build, reference


def pack(w):
    # One tuple per column, copied from the current parameter values.
    return tuple(zip(*w, strict=True))


def packed_layer(x, columns, bias):
    return [[max(0, sum(a * c for a, c in zip(row, col, strict=True)) + b)
             for col, b in zip(columns, bias, strict=True)] for row in x]


class Weights:
    """Private immutable versions. Serial calls. All writes go through set()."""

    def __init__(self, w):
        self._w = tuple(map(tuple, w))
        self._generation = 0
        self._packed_at = -1
        self.rebuilds = 0

    def set(self, i, j, value):
        rows = list(map(list, self._w))
        rows[i][j] = value
        self._w = tuple(map(tuple, rows))
        self._generation += 1

    def predict(self, x, b):
        if self._packed_at != self._generation:
            self._columns = pack(self._w)
            self._packed_at = self._generation
            self.rebuilds += 1
        return packed_layer(x, self._columns, b)


def main():
    w = [row.copy() for row in W]
    run = build(2, 3, 2)
    old = run(A, w, BIAS)
    archive = [row.copy() for row in old]
    cached = pack(w)
    private = Weights(w)
    assert private.predict(A, BIAS) == private.predict(A, BIAS) == old
    assert private.rebuilds == 1
    alias = w[2]
    alias[1] = 0
    new = run(A, w, BIAS)
    stale = packed_layer(A, cached, BIAS)
    private.set(2, 1, 0)
    fresh = private.predict(A, BIAS)
    assert new == fresh == reference(A, w, BIAS)[1]
    assert archive == old == stale != new and private.rebuilds == 2
    print("same parameter row", alias is w[2], "compiled calls", run.calls)
    print("first result still held", old)
    print("current input", new)
    print("old pack", stale)
    print("refreshed", fresh, "packs for three predictions", private.rebuilds)


if __name__ == "__main__":
    main()
