"""One row per undirected edge. Orientation specifies the reported difference."""
X = [1, 4, 2, 7]
EDGES = [(0, 1, 2), (1, 0, 1), (1, 2, 3), (2, 2, 4)]


def apply(matrix, x):
    return [sum(a*b for a, b in zip(row, x, strict=True)) for row in matrix]


def evaluate(edges, x):
    edges, x = list(edges), list(x)
    vertices = range(len(x))
    y = [0]*len(x)
    d, z = [], []
    for s, t, w in edges:
        if s not in vertices or t not in vertices:
            raise ValueError('vertex outside graph')
        d.append(x[t]-x[s])
        z.append(w*d[-1])
        y[t] += z[-1]
        y[s] -= z[-1]

    incidence = [[int(i == t)-int(i == s) for i in vertices] for s, t, _ in edges]
    lap = [[sum(row[i]*w*row[j] for row, (_, _, w) in zip(incidence, edges))
            for j in vertices] for i in vertices]
    assert d == apply(incidence, x)
    assert y == apply(lap, x)
    energy = sum(w*u*u for u, (_, _, w) in zip(d, edges))
    assert energy == sum(a*b for a, b in zip(x, y))
    return d, z, y, energy, lap


def groups(edges, n):
    # Components of the graph restricted to edges of strictly positive weight.
    labels = list(range(n))
    for s, t, w in edges:
        if s not in range(n) or t not in range(n):
            raise ValueError('vertex outside graph')
        if w > 0:
            old, new = labels[t], labels[s]
            labels = [new if lab == old else lab for lab in labels]
    return [[i for i, name in enumerate(labels) if name == c] for c in sorted(set(labels))]


def channels(x, t):
    # x has one row per vertex, t projects its channels to a scalar.
    x, t = [list(row) for row in x], list(t)
    if len(x) != len(X) or any(len(row) != len(t) for row in x):
        raise ValueError('one row per vertex and one weight per channel')
    before = apply(x, t)
    d1, _, y1, *_ = evaluate(EDGES, before)
    columns = [evaluate(EDGES, col) for col in zip(*x, strict=True)]
    raw = [tuple(res[0][e] for res in columns) for e in range(len(EDGES))]
    y2 = apply([[res[2][i] for res in columns] for i in range(len(x))], t)
    assert apply(raw, t) == d1 and y1 == y2
    return before, list(raw), d1, y1


if __name__ == '__main__':
    for kind, edges in [('base', EDGES), ('reverse a', [(1, 0, 2), *EDGES[1:]]),
                        ('zero c', [*EDGES[:2], (1, 2, 0), EDGES[-1]])]:
        d, z, y, energy, lap = evaluate(edges, X)
        print(kind, 'D x', d, 'W D x', z, 'L x', y, 'energy', energy)
        print('L', lap, 'positive components', groups(edges, 4))
    print('negative pair', evaluate([(0, 1, 1), (1, 0, -1)], [1, 4]))
    x = list(zip(X, [2, 1, 0, -1]))
    for shift in [0, 1]:
        x[1] = (4+2*shift, 1-shift)
        print('X T, D X, D (X T), L (X T)', channels(x, [1, 2]))
