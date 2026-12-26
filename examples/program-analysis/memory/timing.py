"""Two structured families. Not a benchmark of production implementations."""
import platform
from statistics import median
from time import perf_counter_ns

from inclusion import solve
from unify import Classes


def instance(n, shared):
    code = []
    for i in range(n):
        code.append(("&", f"p{i}", f"a{i}"))
    for i in range(n):
        code.append(("=", "r" if shared else f"r{i}", f"p{i}"))
    if shared:
        code.extend(("=", f"r{i}", "r") for i in range(n))
    queries = [(f"p{i}", f"p{(i+1)%n}") for i in range(n)]
    return code, queries


def trial(code, queries, method):
    start = perf_counter_ns()
    if method == "classes":
        cl = Classes(code)
        test = cl.aliases
        work = cl.solve_cost
    else:
        data, work = solve(code)
        def test(a, b):
            return not data[a].isdisjoint(data[b])
    ready = perf_counter_ns()
    hits = sum(test(a, b) for a, b in queries)
    stop = perf_counter_ns()
    return (ready-start)/1000, (stop-ready)/1000, hits, dict(work)


if __name__ == "__main__":
    print(platform.python_implementation(), platform.python_version(), platform.machine())
    print("family n algorithm build_us query_us hits counters")
    for shared in (False, True):
        for n in (32, 128, 512):
            code, queries = instance(n, shared)
            for method in ("sets", "classes"):
                trial(code, queries, method)
                rows = [trial(code, queries, method) for _ in range(9)]
                build, query, hits, work = zip(*rows)
                assert all(v == (n if method == "classes" and shared else 0) for v in hits)
                print("shared" if shared else "split", n, method,
                      round(median(build), 1), round(median(query), 1), hits[0], work[0])
