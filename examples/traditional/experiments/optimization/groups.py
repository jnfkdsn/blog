"""Chapter 16. Model four lanes of motion.toy/fill. No SIMD instructions required."""
from toycc.interpreter import View

MAX = 2**31 - 1


def grouped(y, x, n, width=4):
    """Conservative versioning. No writes from a failed group before scalar replay."""
    if width < 1:
        raise ValueError("width must be positive")
    i, steps = 0, []
    if n <= 0:
        return 0, steps
    apart = (x.cells is not y.cells or x.start + n <= y.start or y.start + n <= x.start)
    if n <= min(x.length, y.length) and apart:
        while i + width <= n:
            group = x.cells[x.start+i:x.start+i+width]
            if MAX in group:
                steps.append(("replay", i))
                break
            y.cells[y.start+i:y.start+i+width] = [v + 1 for v in group]
            steps.append(("group", i))
            i += width
    while i < n:
        steps.append(("one", i))
        if i >= y.length or i >= x.length:
            return "bounds", steps
        v = x.cells[x.start + i]
        if v == MAX:
            return "overflow", steps
        y.cells[y.start + i] = v + 1
        i += 1
    return n, steps


if __name__ == "__main__":
    for n, start, value in [(n, 5, 30) for n in (0, 1, 4, 5)] + [(4, 1, 30), (4, 5, MAX)]:
        cells = [10, 20, value, 40, 50] + [0] * 5
        result, steps = grouped(View(cells, start, 5), View(cells, 0, 5), n)
        print(n, start, steps, result, cells)
