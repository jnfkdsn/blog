"""Three ordered stages. Each producer reserves its output slot at launch."""
from argparse import ArgumentParser
from fractions import Fraction


def timeline(k, slots):
    if k < 1 or slots < 1:
        raise ValueError("chunks and source slots must be positive")
    a, b, c = Fraction(6, k), 1 + Fraction(8, k), Fraction(4, k)
    free = [0] * slots
    producer = link = consumer = 0
    for i in range(k):
        start = max(producer, free[i % slots])
        producer = start + a
        send = max(producer, link)
        link = send + b
        free[i % slots] = link  # independent destination storage
        consume = max(link, consumer)
        consumer = consume + c
        yield (start, producer), (send, link), (consume, consumer)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, default=2)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")
    for count in [2, 1]:
        print("source slots", count, "compute | send | consume (us)")
        for timing in timeline(args.chunks, count):
            print(" | ".join(f"{float(s):.3f}–{float(e):.3f}" for s, e in timing))
        finish = {k: list(timeline(k, count))[-1][-1][1] for k in range(1, 17)}
        k = min(finish, key=finish.get)
        print("best among 1..16 chunks:", k, "time (us)", finish[k])
