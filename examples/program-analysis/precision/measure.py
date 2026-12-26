"""Optional wall measurements. Not a production cost model or regression gate."""
import platform
from statistics import median
from time import perf_counter
from rules import Rule, combined
from search import cases, certify, grammar, stages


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
    for i in range(-1, 12):
        for name in names[i%3:]+names[:i%3]:
            chosen = plans[name]
            start = perf_counter()
            for a,b in jobs:
                combined(chosen, a, b)
            elapsed = perf_counter()-start
            if i >= 0:
                samples[name].append(elapsed * 1e6 / len(jobs))
    print("microseconds per pair; median of twelve sweeps after one warmup")
    for name, group in samples.items():
        print(name, round(median(group), 3), "sweeps", *(round(x, 3) for x in group))


if __name__ == "__main__":
    report()
