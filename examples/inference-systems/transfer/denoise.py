"""Exact scalar DDIM. Track the distribution, not an individual reconstruction."""

from math import cos, isclose, pi, prod, sin


def evaluate(angles):
    assert angles[0] == pi / 2 and angles[-1] == 0
    x = 1.0
    for t, s in zip(angles, angles[1:]):
        assert t > s
        clean, noise = cos(t) * x, sin(t) * x
        x = cos(s) * clean + sin(s) * noise
    scale = prod(cos(a - b) for a, b in zip(angles, angles[1:]))
    assert isclose(x, scale, abs_tol=1e-12)
    # Linear map of a standard normal. The resulting standard deviation is scale.
    print(f"{len(angles) - 1:>3d}  {scale:.7f}  {scale**2:.7f}  {1 - scale:.7f}")


if __name__ == "__main__":
    print("NFE  std        var        W2")
    for n in (1, 2, 4, 8, 16, 32, 64):
        evaluate([pi / 2 * (1 - i / n) for i in range(n + 1)])
    print("first step spans half of the entire angle")
    for n in (4, 8, 16, 32, 64):
        evaluate([pi / 2] + [pi / 4 * (1 - i / (n - 1)) for i in range(n)])
