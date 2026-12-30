"""Short-lived construction records. MLIR is the input to the existing compiler."""
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from math import prod
from pathlib import Path
import sys
from struct import pack, unpack

from reference.scalar import flatten, shapes

active = ContextVar("active MiniTensor graph", default=None)


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple
    dtype: str = "f32"

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        if (self.dtype != "f32" or len(self.shape) > 2
                or any(type(n) is not int or n < 1 for n in self.shape)
                or 4 * prod(self.shape) >= 2**63):
            raise ValueError(f"expected static f32 rank 0..2 with positive extents, got {self}")


@dataclass(frozen=True)
class Input:
    name: str
    kind: str                # user, parameter or buffer
    source: int | str        # positional index or a key in the source state
    shape: tuple             # before binding
    transform: str = "identity"

    @property
    def bound(self):
        return self.shape[::-1] if self.transform == "transpose" else self.shape


@dataclass(frozen=True)
class Result:
    kind: str
    keys: tuple = ()

    def wrap(self, values):
        if self.kind == "tensor":
            return values[0]
        if self.kind == "dict":
            return dict(zip(self.keys, values, strict=True))
        return tuple(values)


@dataclass(frozen=True)
class Step:
    op: str
    args: tuple
    shape: tuple
    origin: str
    attrs: tuple = ()

    def fields(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in self.attrs}


def location():
    frame = sys._getframe(2)
    while frame.f_globals.get("__name__") == __name__:
        frame = frame.f_back
    return f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}"


def tensor(shape):
    return "tensor<" + "".join(f"{n}x" for n in shape) + "f32>"


def attributes(step):
    attrs = step.fields()
    if "dims" in attrs:
        axes = ", ".join(map(str, attrs["dims"]))
        return " {dims = array<i64" + (": " + axes if axes else "") + ">}"
    if "axis" in attrs:
        keep = str(attrs["keepdims"]).lower()
        return f" {{axis = {attrs['axis']} : i64, keepdims = {keep}}}"
    if "bits" in attrs:
        items = [f"0x{b:08X}" for b in attrs["bits"]]
        if len(items) == 1:
            data = items[0]
        else:
            if len(step.shape) == 2:
                n = step.shape[1]
                items = ["[" + ", ".join(items[i:i+n]) + "]" for i in range(0, len(items), n)]
            data = "[" + ", ".join(items) + "]"
        return " {value = dense<" + data + "> : " + tensor(step.shape) + "}"
    return ""


def quoted(text):
    # MLIR strings accept byte escapes, including in source location names.
    return '"' + ''.join(chr(b) if 32 <= b < 127 and b not in (34, 92)
                         else f"\\{b:02X}" for b in text.encode()) + '"'


@dataclass(frozen=True)
class Program:
    inputs: tuple
    steps: tuple
    returns: tuple
    result: Result

    @property
    def graph(self):
        return {"abi": 1, "mode": "ordered_f32", "inputs": [list(x.bound) for x in self.inputs],
                "steps": [{"op": s.op, "args": list(s.args), "shape": list(s.shape), **s.fields()}
                          for s in self.steps], "returns": list(self.returns)}

    @property
    def schema(self):
        return {"inputs": [dict(slot=i, **asdict(x)) for i, x in enumerate(self.inputs)],
                "result": asdict(self.result), "returns": list(self.returns),
                "origins": {f"v{i}": s.origin for i, s in enumerate(self.steps, len(self.inputs))}}

    @property
    def mlir(self):
        types = [tensor(t) for t in shapes(self.graph)]
        def parameters(ids):
            return ", ".join(f"%v{i}: {types[i]}" for i in ids)
        def signature(ids):
            return ", ".join(types[i] for i in ids)
        def use(ids):
            return ", ".join(f"%v{i}" for i in ids)
        n = len(self.inputs)
        ret = signature(self.returns)
        lines = [f"func.func @entry({parameters(range(n))}) -> ({ret}) {{"]
        for i, s in enumerate(self.steps, n):
            lines.append(f'  %v{i} = "{s.op}"({use(s.args)}){attributes(s)} : ({signature(s.args)})'
                         f' -> {types[i]} loc({quoted(s.origin)})')
        lines.append(f"  return {use(self.returns)} : {ret}")
        return "\n".join(lines) + "\n}\n"


@dataclass(frozen=True, eq=False)
class Value:
    owner: object
    index: int
    shape: tuple

    def __bool__(self):
        raise TypeError(f"{location()}: a symbolic tensor has no Python truth value")

    def __eq__(self, other):
        raise TypeError(f"{location()}: symbolic comparison is unsupported")

    def __getitem__(self, key):
        raise TypeError(f"{location()}: no element access in this language")

    def __setitem__(self, key, value):
        raise TypeError(f"{location()}: no mutation in a pure graph")

    def item(self):
        raise TypeError(f"{location()}: symbolic data has no scalar value")

    def __matmul__(self, other):
        return matmul(self, other)

    def __add__(self, other):
        # Keep the original DSL spelling and graph identity for a column bias.
        if isinstance(other, Value) and len(self.shape) == 2 and other.shape == self.shape[1:]:
            return bias_add(self, other)
        return binary("mt.add", self, other)

    def __sub__(self, other):
        return binary("mt.sub", self, other)

    def __mul__(self, other):
        return binary("mt.mul", self, other)

    def __truediv__(self, other):
        return binary("mt.div", self, other)

    def __radd__(self, other):
        return binary("mt.add", other, self)

    def __rsub__(self, other):
        return binary("mt.sub", other, self)

    def __rmul__(self, other):
        return binary("mt.mul", other, self)

    def __rtruediv__(self, other):
        return binary("mt.div", other, self)

    def __iadd__(self, other):
        raise TypeError(f"{location()}: write an explicit new value instead of +=")

    def __imatmul__(self, other):
        raise TypeError(f"{location()}: write an explicit new value instead of @=")

    def __isub__(self, other):
        raise TypeError(f"{location()}: no in-place updates")

    __imul__ = __itruediv__ = __isub__


class Builder:
    def __init__(self, inputs):
        self.inputs = tuple(inputs)
        self.values = [Value(self, i, TensorSpec(x.bound).shape) for i, x in enumerate(inputs)]
        self.steps = []
        self.closed = False

    def index(self, v, origin):
        if (self.closed or not isinstance(v, Value) or v.owner is not self
                or not 0 <= v.index < len(self.values) or self.values[v.index] is not v):
            raise TypeError(f"{origin}: expected a value from this active graph")
        return v.index

    def emit(self, name, operands, origin, *, shape=None, **attrs):
        if self.closed or (active.get() is not None and active.get() is not self):
            raise TypeError(f"{origin}: expected a value from this active graph")
        args = tuple(self.index(v, origin) for v in operands)
        dims = [v.shape for v in operands]
        match name, dims:
            case "mt.matmul", [(m, k), (other, n)] if k == other:
                out = (m, n)
            case "mt.bias_add", [(m, n), (d,)] if n == d:
                out = (m, n)
            case ("mt.relu" | "mt.rsqrt"), [s]:
                out = s
            case ("mt.add" | "mt.sub" | "mt.mul" | "mt.div"), [a, b] if a == b:
                out = a
            case "mt.constant", []:
                out = shape
            case "mt.broadcast_in_dim", [s]:
                out = shape
                axes = attrs["dims"]
                if (len(s) != len(axes) or not all(type(i) is int and 0 <= i < len(out)
                        for i in axes) or tuple(sorted(set(axes))) != axes or
                        any(d not in (1, out[i]) for d, i in zip(s, axes))):
                    raise ValueError(f"{origin}: invalid broadcast from {s} to {out} via {axes}")
            case ("mt.reduce_sum" | "mt.reduce_max"), [s]:
                a, keep = attrs["axis"], attrs["keepdims"]
                if type(a) is not int or not -len(s) <= a < len(s) or type(keep) is not bool:
                    raise ValueError(f"{origin}: invalid reduction axis or keepdims")
                a = attrs["axis"] = a % len(s)
                out = s[:a] + ((1,) if keep else ()) + s[a+1:]
            case "mt.reshape", [s] if prod(shape) == prod(s):
                out = shape
            case "mt.transpose", [(m, n)]:
                out = (n, m)
            case _:
                raise ValueError(f"{origin}: {name} does not accept {dims}")
        self.steps.append(Step(name, args, TensorSpec(out).shape, origin, tuple(attrs.items())))
        value = Value(self, len(self.values), out)
        self.values.append(value)
        return value

    def finish(self, values, result):
        if self.closed:
            raise ValueError("cannot return from an inactive graph")
        ids = tuple(self.index(v, "return") for v in values)
        if not ids or len(self.values) + len(ids) > 128:
            raise ValueError("expected a nonempty result and at most 128 descriptor slots")
        self.closed = True
        return Program(self.inputs, tuple(self.steps), ids, result)


def expr(name, x, *args, **attrs):
    if not isinstance(x, Value):
        raise TypeError(f"{location()}: expected a symbolic tensor")
    return x.owner.emit(name, (x, *args), location(), **attrs)


def matmul(a, b):
    return expr("mt.matmul", a, b)


def bias_add(a, b):
    return expr("mt.bias_add", a, b)


def rsqrt(a):
    """Ordered f32 division by a separately rounded square root."""
    return expr("mt.rsqrt", a)


def relu(a):
    return expr("mt.relu", a)


def constant(data):
    builder = active.get()
    if builder is None:
        raise TypeError("use constant inside an active @mt.function")
    shape = []
    node = data
    while isinstance(node, list):
        if not node or len(shape) == 2:
            raise ValueError("expected dense scalar, vector or matrix")
        shape.append(len(node))
        node = node[0]
    bits = tuple(unpack("<I", pack("<f", v))[0] for v in flatten(data, shape))
    if len(set(bits)) == 1:
        bits = bits[:1]
    return builder.emit("mt.constant", (), location(), shape=tuple(shape), bits=bits)


def reshape(x, shape):
    return expr("mt.reshape", x, shape=TensorSpec(shape).shape)


def transpose(x):
    return expr("mt.transpose", x)


def broadcast_in_dim(x, shape, dims):
    return expr("mt.broadcast_in_dim", x, shape=TensorSpec(shape).shape, dims=tuple(dims))


def reduce_sum(x, axis, keepdims=False):
    return expr("mt.reduce_sum", x, axis=axis, keepdims=keepdims)


def reduce_max(x, axis, keepdims=False):
    return expr("mt.reduce_max", x, axis=axis, keepdims=keepdims)


def binary(name, x, y):
    if type(x) in (int, float):
        x = constant(x)
    if type(y) in (int, float):
        y = constant(y)
    if not isinstance(x, Value) or not isinstance(y, Value):
        raise TypeError(f"{location()}: expected tensor or numeric literal")
    rank = max(len(x.shape), len(y.shape))
    def pad(s):
        return (1,) * (rank - len(s)) + s
    left, right = pad(x.shape), pad(y.shape)
    if any(a != b and min(a, b) != 1 for a, b in zip(left, right)):
        raise ValueError(f"{location()}: cannot broadcast {x.shape} with {y.shape}")
    shape = tuple(map(max, left, right))
    def expand(v):
        axes = range(rank - len(v.shape), rank)
        return v if v.shape == shape else broadcast_in_dim(v, shape, axes)
    return expr(name, expand(x), expand(y))
