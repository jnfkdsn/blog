"""Deliberately minimal builder. Compare an unsafe default with an explicit boundary."""


class Ref:
    def __init__(self, graph, index):
        self.graph, self.index = graph, index

    def __add__(self, k):
        if type(k) is not int:
            raise TypeError("expected a static integer")
        self.graph.append(("add_scalar", self.index, k))
        return type(self)(self.graph, len(self.graph) - 1)


class Checked(Ref):
    def __bool__(self):
        raise TypeError("no data during construction")


def build(x, n):
    y = x
    for i in range(n):
        y = y + (i + 1)
    return y


def make(n, ref=Ref):
    graph = [("input",)]
    result = build(ref(graph, 0), n)
    return graph, result.index


def execute(program, x):
    graph, result = program
    values = [x]
    for _, prev, k in graph[1:]:
        values.append([a + k for a in values[prev]])
    return values[result]


if __name__ == "__main__":
    p = make(2)
    print(p, execute(p, [2, 3]), execute(p, [10, 20]))
    for ref in (Ref, Checked):
        x = ref([("input",)], 0)
        try:
            print(ref.__name__, "chosen by Python", "yes" if x else "no")
        except TypeError as e:
            print(ref.__name__, e)
