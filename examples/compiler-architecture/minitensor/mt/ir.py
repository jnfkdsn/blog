"""Short-lived construction records. MLIR is the input to the existing compiler."""
from dataclasses import asdict, dataclass
from math import prod
from pathlib import Path
import sys

from reference.scalar import shapes


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple
    dtype: str = "f32"

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        if (self.dtype != "f32" or len(self.shape) not in (1, 2)
                or any(type(n) is not int or n < 1 for n in self.shape)
                or 4 * prod(self.shape) >= 2**63):
            raise ValueError(f"expected a positive static f32 vector/matrix, got {self}")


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


def location():
    frame = sys._getframe(2)
    while frame.f_globals.get("__name__") == __name__:
        frame = frame.f_back
    return f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}"


def tensor(shape):
    return "tensor<" + "x".join(map(str, shape)) + "xf32>"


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
                "steps": [{"op": s.op, "args": list(s.args), "shape": list(s.shape)}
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
            lines.append(f'  %v{i} = "{s.op}"({use(s.args)}) : ({signature(s.args)})'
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
        return bias_add(self, other)

    def __iadd__(self, other):
        raise TypeError(f"{location()}: write an explicit new value instead of +=")

    def __imatmul__(self, other):
        raise TypeError(f"{location()}: write an explicit new value instead of @=")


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

    def emit(self, name, operands, origin):
        args = tuple(self.index(v, origin) for v in operands)
        dims = [v.shape for v in operands]
        match name, dims:
            case "mt.matmul", [(m, k), (other, n)] if k == other:
                out = (m, n)
            case "mt.bias_add", [(m, n), (d,)] if n == d:
                out = (m, n)
            case "mt.relu", [(m, n)]:
                out = (m, n)
            case _:
                raise ValueError(f"{origin}: {name} does not accept {dims}")
        self.steps.append(Step(name, args, TensorSpec(out).shape, origin))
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


def expr(name, x, *args):
    if not isinstance(x, Value):
        raise TypeError(f"{location()}: expected a symbolic tensor")
    return x.owner.emit(name, (x, *args), location())


def matmul(a, b):
    return expr("mt.matmul", a, b)


def bias_add(a, b):
    return expr("mt.bias_add", a, b)


def relu(a):
    return expr("mt.relu", a)
