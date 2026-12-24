"""Two calls, with exact rational arithmetic and two deliberate faults."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Result:
    z: Fraction
    loss: Fraction
    dx: Fraction
    next_w: Fraction


def step(w, x, target, rate=Fraction(1, 4), fault=None):
    if fault not in (None, "early", "discard"):
        raise ValueError(fault)
    w, x, target, rate = map(Fraction, (w, x, target, rate))
    z = w * x
    residual = z - target
    updated = w - rate * residual * x
    dx = residual * (updated if fault == "early" else w)
    return Result(z, residual**2 / 2, dx, w if fault == "discard" else updated)


def trajectory(fault=None):
    w = 3
    for x in (2, 3):
        result = step(w, x, 4, fault=fault)
        yield result
        w = result.next_w


if __name__ == "__main__":
    print("mode step z loss dx next_w")
    for mode in (None, "early", "discard"):
        for i, result in enumerate(trajectory(mode), 1):
            print(mode or "reference", i, result.z, result.loss, result.dx, result.next_w)
