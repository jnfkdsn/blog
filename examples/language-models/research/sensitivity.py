"""Leave all losses as recorded. Change the size representing just one budget."""
import csv
from math import isclose, log2
from statistics import mean
import sys

from fit import best, forecast, runs


def perturb(grids, target=8):
    train = {i: grids[i] for i in range(target)}
    candidates = sorted(grids[target])  # no losses used in the choice
    center = mean(train)
    spread = sum((i-center)**2 for i in train)
    baseline, _, _ = forecast(train, target)
    for where in [None, *train]:
        changed = train.copy()
        old = new = gap = weight = None
        shift = 0.
        if where is not None:
            points = train[where]
            old, new = sorted(points, key=points.get)[:2]
            gap = points[new]-points[old]
            changed[where] = {n: loss for n, loss in points.items() if n != old}
            weight = 1/len(train)+(target-center)*(where-center)/spread
            shift = weight*log2(new/old)
        pred, a, b = forecast(changed, target)
        assert isclose(pred, baseline * 2**shift, rel_tol=1e-12)
        pick = min(candidates, key=lambda n: abs(log2(n/pred)))
        regret = grids[target][pick]-grids[target][best(grids[target])]
        yield ('base' if where is None else where, old, new, gap, weight, a, b, pred, pick, regret)


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('corpus,swap,old,new,gap,weight,intercept,slope,prediction,pick,regret'.split(','))
    for name in ('rw', 'owt2'):
        for row in perturb(runs(name)):
            writer.writerow((name, *row))
