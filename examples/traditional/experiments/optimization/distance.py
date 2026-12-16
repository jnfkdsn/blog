"""Chapter 16. Test a specific read-all / write-all schedule, with small valid i32 inputs."""
from pathlib import Path
from toycc.interpreter import View
from toycc.driver import read_module
from toycc.frontend import tree

bodies, _ = read_module((Path(__file__).resolve().parents[2] / "programs/motion.toy").read_text())


def compare(n, d, width):
    """A positive d puts y to the right of x. Both views contain n elements."""
    if n < 0 or width < 1:
        raise ValueError("bad length or group width")
    x, y = max(-d, 0), max(d, 0)
    initial = [10 * (p + 1) for p in range(max(x, y) + n)]
    expected, actual = initial.copy(), initial.copy()
    result, log = tree.run(bodies["fill"], View(expected, y, n), View(expected, x, n),
                           n, functions=bodies)
    if result != n or log:
        raise AssertionError("this comparison requires a normal scalar run")
    end = n - n % width
    for i in range(0, end, width):
        group = actual[x+i:x+i+width]  # read an entire group before the first write
        actual[y+i:y+i+width] = [a + 1 for a in group]
    for i in range(end, n):
        actual[y+i] = actual[x+i] + 1
    return expected, actual


if __name__ == "__main__":
    for d in (1, 4):
        for width in (4, 8):
            expected, actual = compare(8, d, width)
            print("d", d, "W", width, "scalar", expected[d:], "groups", actual[d:])
