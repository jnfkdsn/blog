"""Small independent checks of the returned plans. Run with python partition/check_plan.py."""
from math import inf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan import chain_table, path_to, cover, enumerate_cover, facility


def buckets():
    samples = ((2, 3, "short"), (5, 1, "long"))
    fees = {2: 7, 5: 7, 8: 7}
    times = {2: 3, 5: 7, 8: 4}
    for solve in (cover, enumerate_cover):
        for data in (list, iter):
            for candidates in (list, iter):
                value, chosen = solve(data(samples), candidates(fees), fees,
                                      lambda x, j: times[j], 1)
                # Reconstruct the assignment from the original demand, not solver state.
                charge = sum(fees[j] for j in chosen)
                for rows, weight, _ in samples:
                    legal = [j for j in chosen if j >= rows]
                    assert legal, (rows, chosen)
                    charge += weight * times[min(legal)]
                assert (value, chosen) == (charge, (8,)) == (23, (8,))
        assert solve(iter(samples), iter([2]), fees, lambda x, j: times[j], 1) == (inf, ())
        assert solve(iter(samples), iter(fees), fees, lambda x, j: inf, 2) == (inf, ())
        assert solve(iter(()), iter(fees), fees, lambda x, j: times[j], 0) == (0, ())


def resident():
    fees, space = {4: 2, 8: 4}, {4: 1, 8: 2}
    costs = {("X",4): 12, ("X",8): 4, ("Y",4): 3, ("Y",8): 7}
    for data in (list, iter):
        value, chosen, routes = facility(data(fees), data("XY"), fees, space, 3, costs, 2)
        assert sum(space[j] for j in chosen) <= 3
        charge = 2 + sum(fees[j] for j in chosen)
        for g, j in zip("XY", routes, strict=True):
            assert j in chosen
            charge += costs[g, j]
        assert value == charge == 15 and routes == (8, 4)


if __name__ == "__main__":
    table = chain_table({(0,1):3, (0,2):5, (1,3):5, (2,4):5, (3,4):3}, 5)
    assert path_to(table, 4) == (0, 2, 4) and table[4][0] == 10
    assert path_to(table, 5) == () and table[5][0] == inf
    buckets()
    resident()
    print("前驱回溯、分桶覆盖与费用、常驻集合与分派均已核对")
