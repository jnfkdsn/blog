"""Three time scales and a minimal residual quantizer. No sound card or data files."""

from itertools import product
from math import sin, pi


def acoustic_rows(frames):
    blocks, tail = divmod(frames, 100)
    return blocks * 13 + (tail + 7) // 8


def quantize(z, books):
    residual = z
    indices = []
    for book in books:
        i = min(range(len(book)), key=lambda j: abs(residual - book[j]))
        indices.append(i)
        residual -= book[i]
    return tuple(indices), z - residual


if __name__ == "__main__":
    for frames in [96, 99, 100, 101, 104, 200]:
        print(
            f"Mel {frames:3}  one pass {(frames + 7) // 8:2}  per 100 {acoustic_rows(frames):2}"
        )
    assert acoustic_rows(200) == 26
    # Every linear spectral coefficient flips sign; power discards that sign.
    samples = [sin(2 * pi * 440 * n / 16000) for n in range(400)]
    from cmath import exp

    def power(x):
        return [
            abs(sum(v * exp(-2j * pi * n * k / 400) for n, v in enumerate(x))) ** 2
            for k in range(201)
        ]

    ref = power(samples)
    other = power([-v for v in samples])
    print(
        "rectangular window peak bin",
        max(range(201), key=ref.__getitem__),
        "sign-flip max power error",
        max(abs(a - b) for a, b in zip(ref, other)),
    )
    assert ref == other
    books = [[0, 4], [-1, 0, 2]]
    for z in (3.2, 2.1):
        idx, value = quantize(z, books)
        best = min(product(*books), key=lambda row: abs(sum(row) - z))
        print("z", z, "indices", idx, "greedy", value, "joint", sum(best))
    assert quantize(2.1, books) == ((1, 0), 3)
    print(
        "samples per output frame",
        2 * 2 * 8 * 5 * 4 * 3,
        "at 24 kHz",
        1920 / 24000,
        "s",
    )
