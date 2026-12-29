"""Run in the pinned vLLM environment. Pure selection, no model initialization."""

from dataclasses import replace
from pad_policy import Desc, Mode, select


def run():
    grid = (1, 2, 4, 8, 16, 32, 64, 128, 192)
    hit = []
    for n in range(1, 193):
        p = next(x for x in grid if x >= n)
        desc = Desc(Mode.PIECEWISE, p, None)
        for r in range(1, min(n, 4) + 1):
            d = select(desc, r, n, None, None, 0, 1)
            if 33 <= n <= 42 or 65 <= n <= 85:
                assert d == Desc(Mode.NONE, n, r)
                if r == 1:
                    hit.append(n)
            else:
                assert d is desc
            assert select(desc, r, n, 1, None, 0, 1) is desc
            assert select(desc, r, n, None, 3, 0, 1) is desc
            assert select(desc, r, n, None, None, 1, 1) is desc
            assert select(desc, r, n, None, None, 0, 2) is desc
            for other in [
                Desc(Mode.FULL, p, r),
                Desc(Mode.NONE, n, r),
                replace(desc, num_ubatches=2),
                replace(desc, num_active_loras=2),
            ]:
                assert select(other, r, n, None, None, 0, 1) is other
    # The real ladder does not include 63. Add this one synthetic equality case.
    tie = Desc(Mode.PIECEWISE, 63, None)
    assert select(tie, 2, 42, None, None, 0, 1) is tie
    for r, n in [(0, 33), (5, 33), (2, 193)]:
        huge = Desc(Mode.PIECEWISE, 320, None)
        assert select(huge, r, n, None, None, 0, 1) is huge
    print("Changed rows:", hit)


if __name__ == "__main__":
    run()
