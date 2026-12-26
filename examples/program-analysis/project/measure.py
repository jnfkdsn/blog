"""Measure only transfer and selection of an upper-bound check, CPython CPU."""
from itertools import permutations
import platform
from statistics import median
from time import perf_counter_ns
import tracemalloc
from study import cases, predict, discharge

METHODS = ["old","ends","parts"]


def compile_rows(rows,method):
    return bytearray(discharge(predict(a,b,method),8) for a,b in rows)


def report():
    rows = [(a,b) for a,b,_ in cases()]
    print(platform.python_implementation(),platform.python_version(),platform.machine(),len(rows),"pairs")
    samples = {m:[] for m in METHODS}
    orders = list(permutations(METHODS))
    schedule = orders + orders[::-1]
    print("warmup", *METHODS)
    for i,order in enumerate(schedule,1):
        print("round", i, *order)
    for round_id,order in enumerate([METHODS] + schedule):
        for m in order:
            start = perf_counter_ns()
            decisions = compile_rows(rows,m)
            dt = perf_counter_ns()-start
            if round_id:
                samples[m].append(dt/1e6)
            del decisions
    for m,times in samples.items():
        tracemalloc.start()
        decisions = compile_rows(rows,m)
        retained,peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(m,"omit",sum(decisions),"ms median",round(median(times),3),
              "traced retained/peak",retained,peak)
        print(" ",*(round(t,3) for t in times))


if __name__=="__main__":
    report()
