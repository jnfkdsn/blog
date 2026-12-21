"""Hold out a whole compute budget. Does the model-size forecast lead to a good choice?"""
from collections import defaultdict
import csv
from math import log2
from pathlib import Path
from statistics import mean


def runs(corpus):
    grids = defaultdict(dict)
    for row in csv.DictReader(Path(__file__).with_name('runs.csv').open()):
        if row['corpus'] != corpus:
            continue
        k, d, depth, s = (int(row[c]) for c in ('k', 'd', 'layers', 'validation_step'))
        f = 256 * ((8*d//3 + 255)//256)
        n = ((4*d + 3*f)*depth + 50432)*d
        actual = 6*n*s*256*2048
        assert int(row['N']) == n and abs(actual/(1e17 * 2**k) - 1) <= .01
        assert n not in grids[k]
        grids[k][n] = float(row['loss'])
    assert set(grids) == set(range(9))
    return grids


def best(points):
    return min(points, key=points.get)


def estimate(points, interpolate=False):
    """x coordinate of lowest measured point or vertex of local quadratic in log size."""
    peak = best(points)
    x = log2(peak/1e6)
    if not interpolate:
        return x
    keys = sorted(points)
    i = keys.index(peak)
    if i == 0 or i == len(keys)-1:
        raise ValueError("minimum not bracketed")
    l, r = keys[i-1], keys[i+1]
    u, v = log2(l/peak), log2(r/peak)
    left = (points[l]-points[peak])/u
    right = (points[r]-points[peak])/v
    a = (right-left)/(v-u)
    b = right-a*v
    assert a > 0 and u < -b/(2*a) < v
    return x - b/(2*a)


def fit(train, interpolate=False, slope=None):
    # regress on the nominal doubling index, not the rounded step count
    y = {k: estimate(p, interpolate) for k, p in train.items()}
    center = mean(y)
    if slope is None:
        slope = sum((k-center)*v for k, v in y.items()) / sum((k-center)**2 for k in y)
    return mean(y.values()) - slope*center, slope


def forecast(train, target, **kwargs):
    a, b = fit(train, **kwargs)
    return 1e6 * 2**(a + b*target), a, b


if __name__ == '__main__':
    for corpus in ('rw', 'owt2'):
        grids = runs(corpus)
        with Path(__file__).with_name("runs.csv").open() as source:
            ratios = {int(row["N"]): int(row["layers"])*int(row["d"])*2049/int(row["N"])
                      for row in csv.DictReader(source) if row["corpus"] == corpus}
        print(corpus, "causal interaction / linear matrix cost (N in millions, %)")
        print(" ".join("%.3f:%.3f" % (n/1e6, r*100) for n, r in sorted(ratios.items())))
        print(corpus, 'measured best N in millions',
              *['%.3f' % (best(grids[k])/1e6) for k in range(9)])
        for h in (5, 6, 7, 8):
            for options in ({}, {'slope': .5}, {'interpolate': True}):
                train = {k: grids[k] for k in range(h)}
                test = grids[h]
                pred, a, b = forecast(train, h, **options)
                # Choose using sizes alone, then look up the losses.
                pick = min(test, key=lambda n: abs(log2(n/pred)))
                opt = best(test)
                print(h, options, 'intercept %.6f slope %.6f predict %.3f pick %.3f best %.3f gap %.7f'
                      % (a, b, pred/1e6, pick/1e6, opt/1e6, test[pick]-test[opt]))
        print('holdout', sorted(grids[8].items()))
