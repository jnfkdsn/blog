"""Call row.c with separate inputs and outputs on Linux. No timing."""
from ctypes import CDLL, POINTER, c_float, c_size_t
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def exercise(center):
    center.argtypes = [c_size_t, c_size_t] + [POINTER(c_float)] * 4
    center.restype = c_size_t
    tests = 0
    for n in (1, 3, 5, 16, 17, 33):
        vector = c_float * n
        for all_negative in (False, True):
            x = vector(*([-7]*n if all_negative else [j % 13 - 6 for j in range(n)]))
            b = vector(*(j*3 % 11 - 5 for j in range(n)))
            inputs = list(x), list(b)
            scores = [u+v for u, v in zip(x, b)]
            expected = [v-max(scores) for v in scores]
            for pair in (False, True):
                for keep in range(n+1):
                    y = vector(*([float("nan")]*n))
                    t = vector(*([float("nan")]*n)) if pair else None
                    count = center(n, keep, x, b, y, t)
                    assert (list(x), list(b)) == inputs
                    assert list(y) == expected and count == 2*n-keep
                    if pair:
                        y[0] += 1
                        assert list(t) == scores
                        t[0] += 2
                        assert list(y) == [expected[0]+1, *expected[1:]]
                    if n == 17 and keep in (0, 7, 17) and not all_negative:
                        print("pair", pair, "keep", keep, "adds", count, "y[16]", y[16])
                    tests += 1
    print("checked", tests, "calls")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    with TemporaryDirectory() as directory:
        lib = Path(directory) / "row.so"
        subprocess.run(["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-fPIC", "-shared",
                        str(Path(__file__).with_name("row.c")), "-o", str(lib)], check=True)
        exercise(CDLL(str(lib)).center)
