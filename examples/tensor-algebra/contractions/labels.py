"""Small integer specification. A tensor is (extents, {coordinate: value})."""
from itertools import product
from math import prod
from string import ascii_letters


def coords(shape):
    shape = tuple(shape)
    if 0 in shape:
        return iter(())
    return product(*(range(n) for n in shape))


def table(shape, values):
    shape = tuple(shape)
    if any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("invalid extent")
    return shape, dict(zip(coords(shape), values, strict=True))


def strict(equation, *inputs):
    """No broadcasting, implicit labels or ellipses. Enumerate each distinct label once."""
    left, out = equation.split('->')
    operands = left.split(',')
    extents = {}
    for labels, (shape, _) in zip(operands, inputs, strict=True):
        for label, n in zip(labels, shape, strict=True):
            if label not in ascii_letters or extents.setdefault(label, n) != n:
                raise ValueError("invalid label or inconsistent extent")
    if len(set(out)) != len(out) or not set(out) <= set(extents):
        raise ValueError("invalid output")
    target = tuple(extents[v] for v in out)
    result = dict.fromkeys(coords(target), 0)
    for values in coords(extents.values()):
        point = dict(zip(extents, values, strict=True))
        def project(word):
            return tuple(point[v] for v in word)
        result[project(out)] += prod(t[project(word)]
                                    for word, (_, t) in zip(operands, inputs, strict=True))
    return target, result


if __name__ == '__main__':
    x = table((3, 3), range(1, 10))
    for word in ['ii->i', 'ii->', 'ij->', 'ij->i', 'ij->ji']:
        print(word, strict(word, x))
    for word in ['ij->i', 'ij->j', 'ij->']:
        print('empty', word, strict(word, table((2, 0), [])))
    print('scalar', strict(',i->i', table((), [2]), table((2,), [3, 4])))
