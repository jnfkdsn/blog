"""A small owning wrapper for entry.c, using standard-library ctypes."""

from ctypes import CDLL, POINTER, Structure, c_float, c_int, c_size_t
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from views import View

HERE = Path(__file__).resolve().parent
Ptr = POINTER(c_float)
MAX = c_size_t(-1).value


class Table(Structure):
    _fields_ = [("base", Ptr)] + [
        (name, c_size_t) for name in ("capacity", "m", "n", "offset", "row", "col")
    ]


@contextmanager
def build():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "entry.so"
        run(
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-shared",
                "-fPIC",
                HERE / "entry.c",
                HERE.parent / "schedules" / "row.c",
                "-o",
                path,
            ],
            check=True,
        )
        fn = CDLL(str(path)).evaluate
        fn.argtypes = (Table, Table, Ptr, Ptr, c_size_t)
        fn.restype = c_int
        yield fn


def bind(v):
    # Convert a Python list once, retaining its holes and its element order.
    if any(k > MAX for k in (v.m, v.n, v.offset, v.row, v.col)):
        raise OverflowError("metadata does not fit size_t")
    if any(type(x) is not int or abs(x) > 8 for x in v.data):
        raise ValueError("require integers in [-8, 8]")
    storage = (c_float * len(v.data))(*v.data)
    return storage, Table(storage, len(storage), v.m, v.n, v.offset, v.row, v.col)


def call(fn, x, b, pair):
    x_owner, source = bind(x)
    b_owner, bias = bind(b)
    count = x.m * x.n
    y = (c_float * count)()
    t = (c_float * count)() if pair else None
    status = fn(source, bias, y, t, count)
    if status:
        raise ValueError(f"entry rejected arguments: {status}")
    return (y, t) if pair else y


def check(fn):
    # Construct the reference from logical rows, not from the strides in C.
    count = 0
    for m, n, pair in product((0, 1, 2, 5), (1, 3, 17), (True, False)):
        rows = [[(i * n + j) % 13 - 6 for j in range(n)] for i in range(m)]
        for r, c in ((n, 1), (n + 3, 1), (1, m), (2 * n, 2), (0, 1)):
            data = [8] * (3 + m * (2 * n + 3) + n)
            x = View(data, m, n, 2, r, c)
            logical = rows if r else rows[:1] * m
            for i, row in enumerate(logical):
                for j, v in enumerate(row):
                    data[2 + i * r + j * c] = v
            for step in (0, 1, 2):
                b = View([j % 9 - 4 for j in range(2 * n)], 1, n, 1, 0, step)
                scores = [[v + b.read(0, j) for j, v in enumerate(row)] for row in logical]
                expected = [v - max(row) for row in scores for v in row]
                out = call(fn, x, b, pair)
                if pair:
                    y, t = out
                    assert list(t) == [v for row in scores for v in row]
                    if m:
                        t[0] = 100
                else:
                    y = out
                assert list(y) == expected
                count += 1
    print(count, "valid calls")


if __name__ == "__main__":
    with build() as fn:
        x = View([8, 2, 8, -1, 8, 3, 8, 0, 8, 0, 8, 0], 2, 3, 1, 6, 2)
        b = View([1, 0, -2], 1, 3, 0, 0, 1)
        y, t = call(fn, x, b, True)
        print("pair", list(y), list(t))
        single = call(fn, x, b, False)
        single[1] = 80
        t[0] = 90
        assert list(y) == [0, -4, -2, 0, -1, -3]
        print("first y after other writes", list(y))

        # Every negative check must return before the first output store.
        x_owner, source = bind(x)
        b_owner, bias = bind(b)
        untouched = [123] * 6
        y = (c_float * 6)(*untouched)
        t = (c_float * 6)(*untouched)
        for field, value, status in [
            ("n", 4, 1),
            ("capacity", 11, 2),
            ("row", MAX, 2),
            ("col", MAX, 2),
        ]:
            bad = Table.from_buffer_copy(source)
            setattr(bad, field, value)
            assert fn(bad, bias, y, t, 6) == status
            assert list(y) == list(t) == untouched
        assert fn(source, bias, y, t, 5) == 3
        assert list(y) == list(t) == untouched
        print("shape, input bounds, large strides and output capacity rejected")
        check(fn)
