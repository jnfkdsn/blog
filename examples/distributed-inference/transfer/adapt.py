"""Causal three-chunk replay, no device timing. Sizes in MiB and times in ms."""
from argparse import ArgumentParser
from fractions import Fraction

# Eligible encodings in descending quality order. Encoding work is prepaid.
MODES = [("large", 4), ("small", 1)]


def replay(rates, deadline=7, estimate=4):
    """Predict the cost of the remaining suffix. Only commit one chunk at a time."""
    left = Fraction(deadline)
    estimate = Fraction(estimate)
    for i, actual in enumerate(rates):
        count = len(rates) - i
        costs = [count * size / estimate for _, size in MODES]
        choice = next((mode for mode, cost in zip(MODES, costs) if cost <= left), None)
        if choice is None:
            yield i, left, estimate, costs, "no-fit", None
            return
        mode, size = choice
        # The actual rate becomes observable only after choosing the encoding.
        duration = Fraction(size) / actual
        yield i, left, estimate, costs, mode, duration
        left -= duration
        estimate = size / duration


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=Fraction, default=7, help="initial transfer budget")
    parser.add_argument("--rates", type=Fraction, nargs=3, default=[1, 4, 4],
                        help="realized throughput of each transfer, MiB/ms")
    args = parser.parse_args()
    if args.deadline <= 0 or min(args.rates) <= 0:
        parser.error("rates and deadline must be positive")
    print("chunk | ms left | MiB/ms estimate | suffix ms large/small | choice | actual ms")
    for i, left, estimate, costs, choice, duration in replay(args.rates, args.deadline):
        print(i + 1, float(left), float(estimate), [float(t) for t in costs],
              choice, "-" if duration is None else float(duration))
    if duration is None:
        print("no encoding fits the estimated budget, stop")
    elif left < duration:
        print("finished late by", float(duration - left), "ms")
    else:
        print("finished with", float(left - duration), "ms left")
