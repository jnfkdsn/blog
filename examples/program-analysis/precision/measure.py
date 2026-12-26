"""Optional wall measurements. Not a production cost model or regression gate."""
import platform
from statistics import median
from time import perf_counter
from rules import Rule, combined
from search import cases, certify, grammar, stages


def orders(names):
    """Three balanced four-round blocks. Only the four named plans are timed."""
    a,b,c,d = names
    for row in ((a,b,c,d), (a,c,d,b), (a,d,b,c)):
        for i in range(4):
            # Across the four starts each ordered pair occurs once as neighbors.
            yield tuple(row[(i+j) % 4] for j in (0,1,3,2))


def report():
    print(platform.python_implementation(), platform.python_version(), platform.machine())
    start = perf_counter()
    data = list(cases())
    t1 = perf_counter()
    bank = certify(data, grammar())
    t2 = perf_counter()
    plans = {label: chosen for label, _, chosen, _ in stages(bank)}
    t3 = perf_counter()
    print("one build, milliseconds")
    for label, sec in [("oracle", t1-start), ("generate and verify", t2-t1), ("three selections", t3-t2)]:
        print(label, round(sec*1000, 3))
    jobs = [(a,b) for a,b,_ in data]
    # Same information as products, obtained with a different second component.
    plans["both-orders"] = [Rule("add", ("ab",)), Rule("add", ("ba",))]
    names = list(plans)
    samples = {name: [] for name in names}
    schedule = list(orders(names))
    print("warmup", *names)
    for i, order in enumerate(schedule,1):
        print("round", i, *order)
    for i, order in enumerate([names] + schedule):
        for name in order:
            chosen = plans[name]
            start = perf_counter()
            for a,b in jobs:
                combined(chosen, a, b)
            elapsed = perf_counter()-start
            if i:
                samples[name].append(elapsed * 1e6 / len(jobs))
    print("microseconds per pair, median of twelve sweeps after one warmup")
    for name, group in samples.items():
        print(name, round(median(group), 3), "sweeps", *(round(x, 3) for x in group))


if __name__ == "__main__":
    report()
