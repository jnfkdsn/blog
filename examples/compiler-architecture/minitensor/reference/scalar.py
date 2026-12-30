"""Independent row-major interpreter for the file form of the source graph."""
from ctypes import c_float
from itertools import product
from math import copysign, inf, isnan, nan, prod, sqrt
from struct import pack, unpack


def f32(x):
    return c_float(x).value


def require(cond, message):
    if not cond:
        raise ValueError(message)


def valid(s):
    return (isinstance(s, list) and len(s) <= 2 and all(type(n) is int and n > 0 for n in s)
            and prod(s) * 4 < 2**63)


def shapes(graph):
    require(graph["abi"] == 1 and graph["mode"] == "ordered_f32", "unknown semantics")
    types = list(graph["inputs"])
    require(graph["returns"] and all(valid(s) for s in types), "invalid interface")
    for step in graph["steps"]:
        name, args, result = step["op"], step["args"], step["shape"]
        require(valid(result), f"invalid result shape {result}")
        require(all(type(i) is int and 0 <= i < len(types) for i in args), "bad use")
        fields = {"op", "args", "shape"}
        operands = [types[i] for i in args]
        match name, operands:
            case "mt.matmul", [[m, k], [kk, n]] if k == kk:
                out = [m, n]
            case "mt.bias_add", [[m, n], [d]] if n == d:
                out = [m, n]
            case ("mt.relu" | "mt.rsqrt"), [s]:
                out = s
            case ("mt.add" | "mt.sub" | "mt.mul" | "mt.div"), [a, b] if a == b:
                out = a
            case "mt.constant", []:
                fields.add("bits")
                bits = step["bits"]
                require(len(bits) in (1, prod(result)) and
                        all(type(v) is int and 0 <= v < 2**32 for v in bits), "invalid f32 literal")
                out = result
            case "mt.broadcast_in_dim", [s]:
                fields.add("dims")
                axes = step["dims"]
                require(len(axes) == len(s) and all(type(i) is int and 0 <= i < len(result)
                        for i in axes) and axes == sorted(set(axes)), "invalid axis map")
                require(all(n in (1, result[i]) for n, i in zip(s, axes)), "broadcast extent")
                out = result
            case ("mt.reduce_sum" | "mt.reduce_max"), [s]:
                fields.update(("axis", "keepdims"))
                a, keep = step["axis"], step["keepdims"]
                require(type(a) is int and 0 <= a < len(s) and type(keep) is bool, "reduction axis")
                out = s[:a] + ([1] if keep else []) + s[a+1:]
            case "mt.transpose", [[m, n]]:
                out = [n, m]
            case "mt.reshape", [s] if prod(result) == prod(s):
                out = result
            case _:
                raise ValueError(f"invalid {name} on {operands}")
        require(set(step) == fields and out == result, f"wrong attributes or result for {name}")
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
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    return [list(flat[i:i + shape[1]]) for i in range(0, len(flat), shape[1])]


def divide(x, y):
    if y != 0:
        return f32(x / y)
    if x == 0 or isnan(x):
        return nan
    return copysign(inf, x) * copysign(1., y)


def maximum(a, b):
    if isnan(a) or isnan(b):
        return nan
    if a == b == 0:
        return -0. if copysign(1., a) == copysign(1., b) == -1 else 0.
    return max(a, b)


def evaluate(step, types, values):
    op, args, shape = step["op"], step["args"], step["shape"]
    if op == "mt.constant":
        data = [unpack("<f", pack("<I", bits))[0] for bits in step["bits"]]
        return data * prod(shape) if len(data) == 1 else data
    x, source = values[args[0]], types[args[0]]
    if op == "mt.reshape":
        return x[:]   # values always follow logical row order
    if op == "mt.rsqrt":
        return [nan if a < 0 else divide(1., f32(sqrt(a))) for a in x]
    if op == "mt.relu":
        return [0.0 if a < 0.0 else a for a in x]
    if op == "mt.transpose":
        return [x[i*source[1]+j] for j in range(source[1]) for i in range(source[0])]
    if op == "mt.broadcast_in_dim":
        out = []
        for pos in product(*(range(n) for n in shape)):
            offset = 0
            for length, axis in zip(source, step["dims"]):
                offset = offset * length + (0 if length == 1 else pos[axis])
            out.append(x[offset])
        return out
    if op in ("mt.reduce_sum", "mt.reduce_max"):
        # Partition flat input by destination, irrespective of keepdims.
        axis = step["axis"]
        stride = prod(source[axis+1:])
        is_sum = op == "mt.reduce_sum"
        out = [0. if is_sum else -inf] * prod(shape)
        for p, v in enumerate(x):
            q = p // (stride * source[axis]) * stride + p % stride
            out[q] = f32(out[q] + v) if is_sum else maximum(out[q], v)
        return out
    y = values[args[1]]
    if op == "mt.matmul":
        (m, n), k = shape, source[1]
        out = []
        for i in range(m):
            for j in range(n):
                total = 0.0
                for t in range(k):
                    term = f32(x[i*k + t] * y[t*n + j])
                    total = f32(total + term)
                out.append(total)
        return out
    if op == "mt.bias_add":
        return [f32(a + y[p % shape[1]]) for p, a in enumerate(x)]
    fn = {"mt.add": lambda a,b: f32(a+b), "mt.sub": lambda a,b: f32(a-b),
          "mt.mul": lambda a,b: f32(a*b), "mt.div": divide}[op]
    return [fn(a, b) for a, b in zip(x, y, strict=True)]


def interpret(graph, inputs, trace=False):
    types = shapes(graph)
    require(len(inputs) == len(graph["inputs"]), "bad arity")
    values = [flatten(x, s) for x, s in zip(inputs, types)]
    for step in graph["steps"]:
        out = evaluate(step, types, values)
        if trace:
            print(f"v{len(values)}", step["op"], nested(out, step["shape"]))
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
