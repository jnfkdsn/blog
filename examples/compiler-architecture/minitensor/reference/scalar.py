"""Independent row-major interpreter for the file form of the source graph."""
from ctypes import c_float
from math import isnan, prod
from struct import pack


def f32(x):
    return c_float(x).value


def require(cond, message):
    if not cond:
        raise ValueError(message)


def shapes(graph):
    require(graph["abi"] == 1 and graph["mode"] == "ordered_f32", "unknown semantics")
    types = list(graph["inputs"])
    require(types and graph["returns"], "empty interface")
    for s in types:
        require(len(s) in (1, 2) and all(type(n) is int and n > 0 for n in s)
                and prod(s) * 4 < 2**63, f"invalid input shape {s}")
    for step in graph["steps"]:
        name, args = step["op"], step["args"]
        require(all(type(i) is int and 0 <= i < len(types) for i in args), "bad use")
        operands = [types[i] for i in args]
        match name, operands:
            case "mt.matmul", [[m, k], [kk, n]] if k == kk:
                out = [m, n]
            case "mt.bias_add", [[m, n], [d]] if n == d:
                out = [m, n]
            case "mt.relu", [[m, n]]:
                out = [m, n]
            case _:
                raise ValueError(f"invalid {name} on {operands}")
        require(out == step["shape"] and prod(out) * 4 < 2**63, f"wrong result for {name}")
        types.append(out)
    require(all(type(i) is int and 0 <= i < len(types) for i in graph["returns"]), "bad return")
    return types


def flatten(tree, shape):
    if not shape:
        require(type(tree) in (int, float), "expected scalar")
        return [f32(tree)]
    require(isinstance(tree, list) and len(tree) == shape[0], f"expected shape {shape}")
    return [x for child in tree for x in flatten(child, shape[1:])]


def nested(flat, shape):
    if len(shape) == 1:
        return list(flat)
    return [list(flat[i:i + shape[1]]) for i in range(0, len(flat), shape[1])]


def interpret(graph, inputs, trace=False):
    types = shapes(graph)
    require(len(inputs) == len(graph["inputs"]), "bad arity")
    values = [flatten(x, s) for x, s in zip(inputs, types)]
    for step in graph["steps"]:
        m, n = step["shape"]
        first, *rest = step["args"]
        x = values[first]
        if step["op"] == "mt.matmul":
            w, k = values[rest[0]], types[first][1]
            out = []
            for i in range(m):
                for j in range(n):
                    total = 0.0
                    for t in range(k):
                        term = f32(x[i*k + t] * w[t*n + j])
                        total = f32(total + term)
                    out.append(total)
        elif step["op"] == "mt.bias_add":
            bias = values[rest[0]]
            out = [f32(a + bias[p % n]) for p, a in enumerate(x)]
        else:  # shapes() already required mt.relu here.
            out = [0.0 if a < 0.0 else a for a in x]
        if trace:
            print(f"v{len(values)}", step["op"], nested(out, [m, n]))
        values.append(out)
    return [nested(values[i], types[i]) for i in graph["returns"]]


def compare(graph, actual, expected):
    types = shapes(graph)
    slots = graph["returns"]
    require(len(actual) == len(expected) == len(slots), "result count")
    for slot, value in enumerate(slots):
        shape = types[value]
        for i, (a, b) in enumerate(zip(flatten(actual[slot], shape), flatten(expected[slot], shape))):
            if isnan(a) and isnan(b):
                continue
            if pack("<f", a) != pack("<f", b):
                raise AssertionError(f"output {slot}, v{value}, flat index {i}: native={a}, expected={b}")
