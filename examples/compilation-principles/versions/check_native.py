"""Exercise the compiler's C ABI separately from timing and from FX."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes as ct

from native import Session, View, check_refs, choose


def check(session):
    calls = 0
    held = None
    for m, n in product((0, 1, 3), (1, 3, 17, 19)):
        for rs, cs, bs in (
            (n, 1, 1),
            (n + 4, 1, 1),
            (1, m, 1),
            (n * 2, 2, 1),
            (0, 1, 2),
            (n, 1, 0),
            (0, 0, 0),
        ):
            data = [i % 15 - 7 for i in range(5 + (m + 2) * (2 * n + 4))]
            x = View(data, m, n, 2, rs, cs)
            b = View([i % 7 - 3 for i in range(2 * n + 1)], 1, n, 1, 0, bs)
            for sig, readable in product(("y", "yt", "ty"), (True, False)):
                actual = session.call(x, b, sig, readable)
                check_refs(actual, sig, x, b)
                if held is None and m and n > 1 and sig == "y":
                    held = (actual, list(actual))
                calls += 1
    assert list(held[0]) == held[1]
    b = View([0] * 17, 1, 17, 0, 0, 1)
    x = View([1] * 17, 1, 17, 0, 17, 1)
    for bad in (View([], 1, 0, 0, 0, 1), View([1] * 3, 1, 3, 0, 3, 1)):
        try:
            session.call(bad, b, "y")
        except ValueError:
            pass
        else:
            raise AssertionError("bad shape accepted")
    x.data.pop()
    try:
        session.call(x, b, "y")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid view after resize")
    # Call the generated function directly with a wrong layout, not via its dispatcher.
    y = (ct.c_float * 51)(*([123] * 51))
    src = (ct.c_float * 51)()
    bias = (ct.c_float * 17)()
    fn = session.get(choose("y", True, 17))
    for args in [(3, 17, 1, 3, 1), (3, 17, 17, 1, 0), (3, 16, 16, 1, 1)]:
        assert fn(*args, src, bias, y, None) == 1
        assert list(y) == [123] * 51
    # Code reuse must not freeze data, even when the address and shape stay the same.
    x.data.append(1)
    before = session.call(x, b, "y")
    b.data[0] = 2
    after = session.call(x, b, "y")
    assert session.trace[-1] == ("y", "row_p17_save_y", "hit")
    assert list(before) == [0] * 17 and list(after) == [0] + [-2] * 16
    print(
        calls,
        "combinations; retained output, invalid views, bias update and three early rejections OK",
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Session(Path(tmp)))
