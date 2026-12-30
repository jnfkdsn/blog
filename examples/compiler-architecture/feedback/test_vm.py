"""Compare reference, stack maps, compiled execution, and an independent closed form."""
from itertools import product
from tempfile import TemporaryDirectory
from machine import Main, Stack, Step, head, record, reference, restore, run, tick
from study import batch


def rows():
    for n in range(8):
        for tags in product("AB", repeat=n):
            yield "".join(tags)


def spec(tags):
    return sum((2*i + 1) * (1 if x == "A" else 3) for i, x in enumerate(tags))


def check_vm():
    points = 0
    for tags in rows():
        assert reference(tags) == (spec(tags), list(range(len(tags))))
        state, events = head(), []
        for i, tag in enumerate(tags):
            s = spec(tags[:i])
            assert state == restore(1, i + 1, s) and events == list(range(i))
            for _ in range(3):
                state, _ = tick(tags, state, events)
            assert state == restore(2, i + 1, s) and events == list(range(i+1))
            state, observed = tick(tags, state, events)
            assert observed == tag and state == Stack(Main("M1", i, s, spec(tags[:i+1])))
            state, _ = tick(tags, state, events)
            points += 2
    assert batch(["A"*63+"B"]*100) == (32120, 14200, 8600)
    assert batch(["B"+"A"*63]*100) == (32120, 14200, 52700)
    assert batch(["B"*63+"A"]*100) == (32120, 63800, 52700)
    print("reference and", points, "stack maps OK")


def check_native():
    from native import build, enter
    calls = forced = 0
    with TemporaryDirectory() as folder:
        for rule, guard in product("AB", ("before", "after")):
            _, history = record(rule, head(), [])
            fn = build(folder, history, guard)
            for tags in rows():
                for start in range(len(tags)+1):
                    before = head(start, spec(tags[:start]))
                    mismatch = next((i for i in range(start, len(tags)) if tags[i] != rule), len(tags))
                    for force in [-1, *range(start, mismatch)]:
                        # Force an exit even on a matching tag. Check the actual cut before resuming.
                        events = list(range(start))
                        state, snap = enter(fn, tags, before, events, force)
                        stop = mismatch if force == -1 else force
                        calls += 1
                        forced += int(force != -1)
                        s = spec(tags[:stop])
                        if stop == len(tags):
                            assert snap is None and state == head(stop, s)
                        else:
                            after = guard == "after"
                            assert snap == (2 if after else 1, stop + 1, s)
                            expect = (Stack(Main("M1", stop, s), Step("S2", stop, s, 2*stop+1))
                                      if after else head(stop, s))
                            assert state == expect
                        assert events == list(range(stop + int(stop < len(tags) and guard == "after")))
                        end = run(tags, state, events)
                        assert end == head(len(tags), spec(tags)) and events == list(range(len(tags)))
    print("native calls", calls, "including forced exits", forced, "OK")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    options = parser.parse_args()
    check_vm()
    if options.native:
        check_native()
