"""Enumerate set-valued boundaries. The factors and labels are names, not extents."""
from itertools import chain


def interface(inputs, output, chosen):
    inputs, chosen = list(inputs), set(chosen)
    if not chosen or not chosen <= set(range(len(inputs))):
        raise ValueError('select input numbers')
    inside = set(chain.from_iterable(inputs[i] for i in chosen))
    rest = set(output)
    for i, factor in enumerate(inputs):
        if i not in chosen:
            rest.update(factor)
    return ''.join(sorted(inside & rest)), ''.join(sorted(inside - rest))


def compare(m, n, p, q):
    return [('AB', m*n*p+m*p*q, m*p), ('BC', n*p*q+m*n*q, n*q)]


def run(sequence):
    factors = ['ij', 'jk', 'kl', 'lm']
    for letter in sequence:
        chosen = {i for i, x in enumerate(factors) if letter in x}
        keep, remove = interface(factors, 'im', chosen)
        assert letter == remove
        factors = [x for i, x in enumerate(factors) if i not in chosen] + [keep]
        print('eliminate', letter, '->', factors)
    assert factors == ['im']


if __name__ == '__main__':
    for ids in [(0, 1), (0, 2), (1, 2), (0, 1, 2)]:
        print('ij,jk,j->ik', ids, 'keep, sum', interface(['ij', 'jk', 'j'], 'ik', ids))
    for sizes in [(10, 100, 5, 50), (100, 10, 50, 5)]:
        print(sizes, 'order, products, first size', compare(*sizes))
    for order in ['jkl', 'jlk']:
        run(order)
