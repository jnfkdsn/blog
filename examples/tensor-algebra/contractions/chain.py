"""Dense matrix chain. Intervals [l,r] include both ends, starting at 1."""


def plan(dims):
    if len(dims) < 2 or any(type(d) is not int or d < 0 for d in dims):
        raise ValueError("need at least one matrix, with nonnegative integer dimensions")
    n = len(dims) - 1
    cost = {(i, i): 0 for i in range(1, n+1)}
    split = {}
    for length in range(2, n+1):
        for l in range(1, n-length+2):
            r = l+length-1
            cost[l, r], split[l, r] = min(
                (cost[l, s] + cost[s+1, r] + dims[l-1]*dims[s]*dims[r], s)
                for s in range(l, r))
    return cost, split


def recover(split, l, r):
    if l == r:
        return l
    s = split[l, r]
    return recover(split, l, s), recover(split, s+1, r)


def trees(leaves):
    """Small independent check. Generate all shapes without consulting costs."""
    if len(leaves) == 1:
        yield leaves[0]
        return
    for count in range(1, len(leaves)):
        for left in trees(leaves[:count]):
            for right in trees(leaves[count:]):
                yield left, right


def evaluate(dims, tree):
    """Infer shapes from leaves and count scalar products along a concrete tree."""
    if isinstance(tree, int):
        return dims[tree-1], dims[tree], 0
    m, k, a = evaluate(dims, tree[0])
    h, n, b = evaluate(dims, tree[1])
    if k != h:
        raise ValueError("incompatible operands")
    return m, n, a+b+m*k*n


if __name__ == '__main__':
    dims = (8, 16, 2, 12, 5)
    n = len(dims)-1
    cost, split = plan(dims)
    for key, s in split.items():
        print(key, 'cost', cost[key], 'split', s)
    print('plan', recover(split, 1, n))
    for tree in trees(tuple(range(1, n+1))):
        print(tree, evaluate(dims, tree)[2])
