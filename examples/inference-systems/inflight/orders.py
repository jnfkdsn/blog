"""All linear extensions of the two chains OH and RND. No clocks."""
from itertools import combinations


def orders():
    for pair in combinations(range(5), 2):
        a, b = iter('OH'), iter('RND')
        yield ''.join(next(a if i in pair else b) for i in range(5))


def inspect(path):
    slot = seen = None
    for op in path:
        if op in 'ON':
            slot = op
        elif op == 'D':
            seen = slot
    return seen, slot


def calculate():
    paths = list(orders())
    safe = [s for s in paths if s.index('O') < s.index('R')]
    for s in paths:
        print(s, *inspect(s), 'drain' if s in safe else '-')
    assert len(paths) == 10 and len(safe) == 4
    assert sum(inspect(s)[0] == 'O' for s in paths) == 2
    assert sum(inspect(s)[1] == 'O' for s in paths) == 3
    assert all(inspect(s) == ('N','N') for s in safe)
    # Costs in abstract ticks. One CPU worker, one compute stream.
    for h,d,g,c in [(3,7,0,5),(3,7,4,5),(9,7,4,5)]:
        start = max(h,d)
        print("plan,device,grammar,next", h,d,g,c, "end", max(start+c, start+g),
              "mask before launch", start+g+c)


if __name__ == '__main__':
    calculate()
