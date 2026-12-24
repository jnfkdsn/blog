"""One tensor-product map in three representations. Integers, nonempty rectangles."""
from itertools import product


def rows(x):
    return [list(row) for row in x]


def transpose(x):
    return list(zip(*x, strict=True))


def matmul(x, y):
    x, columns = rows(x), transpose(y)
    return [[sum(a*b for a, b in zip(row, col, strict=True)) for col in columns]
            for row in x]


def kron(a, b):
    a, b = rows(a), rows(b)
    return [[u*v for u in left for v in right] for left in a for right in b]


def flatten(x):
    return [z for row in x for z in row]


def apply(m, data):
    return flatten(matmul(m, [[v] for v in data]))


def compare(x, a, b):
    x, a, b = rows(x), rows(a), rows(b)
    y = [[sum(a[i][j]*x[j][l]*b[k][l] for j in range(len(x)) for l in range(len(x[0])))
          for k in range(len(b))] for i in range(len(a))]
    assert y == matmul(matmul(a, x), transpose(b))
    assert flatten(y) == apply(kron(a, b), flatten(x))
    assert flatten(transpose(y)) == apply(kron(b, a), flatten(transpose(x)))
    return y


def demo():
    x, a, b = [[1, 2, 3], [4, 5, 6]], [[1, -1], [2, 1]], [[1, 0, 2], [0, 1, -1]]
    y = compare(x, a, b)
    print('direct = A X B^T', y)
    for left, right, table in [(a, b, x), (b, a, transpose(x)), (b, a, x)]:
        print('first row', kron(left, right)[0], 'input', flatten(table),
              'output', apply(kron(left, right), flatten(table)))
    for i, j in product(range(2), range(3)):
        unit = [[int((r, c) == (i, j)) for c in range(3)] for r in range(2)]
        print('unit', i, j, '->', compare(unit, a, b))


if __name__ == '__main__':
    demo()
