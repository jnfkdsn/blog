"""Summarize hybrid.py results and solve the small measured placement problem."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations, pairwise
import json
from pathlib import Path
from statistics import mean, median

from snapshots import linear


def summarize(rows):
    for n in sorted(set(d['rows'] for d in rows)):
        cases = [d for d in rows if d['rows'] == n]
        for group in zip(*(c['trials'] for c in cases)):
            trial = group[0]
            print('prefix', n, 'tail', trial['length'], 'anchor bytes', trial['bytes'],
                  'build ms', round(median(trial['group_ms']), 3),
                  'matrix, TV, forced TV', [round(mean(x[k] for x in group), 6)
                                           for k in ('matrix_relative', 'tv', 'forced_tv')],
                  'accuracy', sum(x['correct'] for x in group), '/', len(group),
                  'answers', [x['greedy'] for x in group])

        changes = []
        comparisons = 0
        for i, case in enumerate(cases, 1):
            for a, b in pairwise(case['trials']):
                assert a['length'] < b['length']
                comparisons += 1
                if b['matrix_relative'] < a['matrix_relative'] and b['tv'] > a['tv']:
                    changes.append((i, a['length'], b['length']))
        print('lower matrix error but larger TV', len(changes), '/', comparisons,
              '(case, from, to)', changes)
        if n == 408:
            for t in cases[6]['trials']:
                print('case 7', t['length'], 'matrix %, TV, answer',
                      round(t['matrix_relative'] * 100, 4), round(t['tv'], 6), t['greedy'])


def ordered_plan(freq, latency, save, sizes, budget):
    """If every request must use the latest saved point. Include each save once."""
    points = (0, *sorted(freq))

    @lru_cache(None)
    def dp(i, left):
        p = points[i]
        options = []
        interval = 0.
        for j in range(i, len(points)):
            t = points[j]
            if j > i and sizes[t] <= left:
                cost, suffix = dp(j, left - sizes[t])
                options.append((interval + save[t] + cost, (t, *suffix)))
            if t:
                interval += freq[t] * latency[p, t]
        return min(*options, (interval, ())) if options else (interval, ())

    return dp(0, budget)


def plan(rows):
    # Enough bytes for one or two snapshots. Allow a cheaper cold start.
    freq = {16: 2, 32: 0, 48: 4, 64: 1, 80: 6}
    start_cost = {int(s): median(d.get('save', [0])) for s, d in rows.items()}
    latency = {(int(s), int(t)): median(measures)
               for s, d in rows.items() for t, measures in d['to'].items()}

    def total(points):
        return sum(start_cost[p] for p in points) + sum(
            f * min(latency[p, t] for p in (0, *points) if p <= t)
            for t, f in freq.items())

    sizes = {int(s): sum(d['bytes'].values()) for s, d in rows.items() if s != '0'}
    for s in [0, *freq]:
        print('from', s, 'bytes', sizes.get(s, 0), 'save ms', round(start_cost[s], 3),
              'to', {t: round(latency[s, t], 3) for t in freq if t >= s})
    for k in (1, 2):
        unit = linear([0, *freq.values()], k)
        steps = tuple(16 * i for i in unit[1])
        budget = sum(sorted(sizes.values(), reverse=True)[:k])
        options = [(total(p), p) for count in range(len(freq) + 1)
                   for p in combinations(freq, count) if sum(sizes[i] for i in p) <= budget]
        best, selected = min(options)
        fixed, placed = ordered_plan(freq, latency, start_cost, sizes, budget)
        enumerated = min(sum(start_cost[s] for s in p) +
                         sum(f * latency[max(s for s in (0, *p) if s <= t), t]
                             for t, f in freq.items()) for _, p in options)
        assert abs(fixed - enumerated) < 1e-7
        print('latest compulsory ms', round(fixed, 3), placed)
        print('budget', budget, 'unit replay rows', unit[0] * 16, steps,
              'unit plan ms', round(total(steps), 3), 'best ms', round(best, 3), selected,
              'cold ms', round(total(()), 3))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'results' / 'recovery')
    args = parser.parse_args()
    for name, action in [('anchors', summarize), ('costs', plan)]:
        data = json.loads((args.directory / (name + '.json')).read_text())
        assert data['experiment'] == name
        action(data['result'])
