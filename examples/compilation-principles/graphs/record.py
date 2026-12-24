"""Record operations on one matrix parameter with a concrete example shape."""
from dataclasses import dataclass
from operator import add, mul


def pair(x):
    t = x * 2
    z = t + t
    return z, t


def branch(x):
    if x.shape[0] == 1:
        return x * 2
    return x + 1


def scale_by_rows(x):
    return x * x.shape[0]


@dataclass(frozen=True, eq=False)
class Value:
    name: str
    shape: tuple
    ops: list

    def binary(self, op, rhs):
        if isinstance(rhs, Value) and rhs.ops is self.ops:
            right = rhs.name
        elif type(rhs) is int:
            right = rhs
        else:
            raise TypeError("expected an integer or a value from the same graph")
        out = "v" + str(len(self.ops) + 1)
        self.ops.append((out, op, self.name, right))
        return Value(out, self.shape, self.ops)

    def __mul__(self, rhs):
        return self.binary("mul", rhs)

    def __add__(self, rhs):
        return self.binary("add", rhs)

    def __bool__(self):
        raise TypeError("only concrete shape fields can be tested here")


def matrix_shape(x):
    if not x or not x[0] or any(len(row) != len(x[0]) for row in x):
        raise ValueError("expected a nonempty rectangular matrix")
    return len(x), len(x[0])


def trace(fn, sample):
    """Concrete shape fields, elementwise +/* and one value or a tuple of values."""
    ops = []
    result = fn(Value("x", matrix_shape(sample), ops))

    def name(v):
        if not isinstance(v, Value) or v.ops is not ops:
            raise TypeError("each output must belong to this graph")
        return v.name

    outputs = tuple(map(name, result)) if isinstance(result, tuple) else name(result)
    return ops, outputs


def replay(graph, x):
    """No guards. The caller must check all assumptions behind the graph."""
    matrix_shape(x)
    ops, outputs = graph
    env = {"x": x}
    for dest, op, left, right in ops:
        fn = {"add": add, "mul": mul}[op]
        env[dest] = [
            [fn(a, right if type(right) is int else env[right][i][j])
             for j, a in enumerate(row)] for i, row in enumerate(env[left])
        ]
    if isinstance(outputs, tuple):
        return tuple(env[key] for key in outputs)
    return env[outputs]


def original(x):
    rows, _ = matrix_shape(x)
    return [[a * 2 if rows == 1 else a + 1 for a in row] for row in x]


if __name__ == "__main__":
    a = [[3, -2]]
    b = a + a
    print("pair", trace(pair, a))
    print("outputs", replay(trace(pair, a), a))
    one = trace(branch, a)
    many = trace(branch, b)
    print("one", one)
    print("many", many)
    for x in (a, b, [[1, 1], [1, 1]], b + a):
        wrong = replay(one, x)
        chosen = replay(one if len(x) == 1 else many, x)
        expected = original(x)
        print(len(x), "row(s): unguarded", wrong[0], "guarded", chosen[0], "source", expected[0])
        assert chosen == expected
    assert replay(one, b) != original(b)

    two = [[3, 4], [3, 4]]
    scaled = trace(scale_by_rows, two)
    print("scale_by_rows", scaled, "same as one", scaled == one)
    three = two + [[3, 4]]
    expected = [[v * len(three) for v in row] for row in three]
    print("3 rows: branch", original(three)[0], "scale_by_rows", expected[0],
          "replay of either graph", replay(scaled, three)[0])
