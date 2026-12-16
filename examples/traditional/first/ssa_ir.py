"""The bridge from the checked teaching language to scalar SSA (Python 3.9+)."""
from dataclasses import dataclass, field

from dataflow import cfg, definition, dominance, operands, uses
from frontend import Parser, Source
import lower
import paths


@dataclass
class Function:
    graph: dict
    params: dict
    result: str
    signatures: dict = field(default_factory=dict)


@dataclass
class SSA:
    graph: dict
    # phis[block][result][incoming block] = operand
    phis: dict
    types: dict


def read_module(text):
    parser = Parser(text)
    module = parser.file()
    if parser.errors:
        raise ValueError(parser.errors)
    source = Source(text)
    bodies = source.bind(module)
    functions = {}
    for name, body in bodies.items():
        sig = source.signatures[name]
        params = {f"v{i}": ty for i, ty in enumerate(sig.params)}
        functions[name] = Function(lower.lower(body), params, sig.result, source.signatures)
    return bodies, functions


def value_type(x, types):
    if type(x) is bool:
        return "bool"
    if type(x) is int and -(2**31) <= x < 2**31:
        return "i32"
    if isinstance(x, str) and x in types:
        return types[x]
    raise ValueError(f"unknown operand {x}")


# Shape of one instruction: number of fields, input types, result type.
RULES = {
    "jump": (2, (), None), "br": (4, ("bool",), None),
    "addr": (4, ("[i32]", "i32"), "place"),
    "load": (3, ("place",), "i32"), "store": (3, ("place", "i32"), None),
    "call": (3, ("i32",), "i32"), "lt": (4, ("i32", "i32"), "bool"),
    **{op: (4, ("i32", "i32"), "i32") for op in ("add", "sub", "mul")},
}


def rule(inst, fn):
    op = inst[0]
    if op == "invoke" and len(inst) >= 3 and inst[2] in fn.signatures:
        sig = fn.signatures[inst[2]]
        return 3 + len(sig.params), sig.params, sig.result
    if op == "ret":
        return 2, (fn.result,), None
    if op == "set":
        return 3, None, "copy"
    if op not in RULES:
        raise ValueError(f"unknown operation {op}")
    return RULES[op]


def original_types(fn, blocks):
    """Recover local types once, before renaming. Input comes from the checked tree."""
    types = dict(fn.params)
    pending = []
    for code in blocks.values():
        for inst in code:
            size, _, ty = rule(inst, fn)
            if len(inst) != size:
                raise ValueError(f"wrong arity: {inst}")
            if ty:
                pending.append((definition(inst), ty, inst))
    while pending:
        rest = []
        for v, ty, inst in pending:
            if ty == "copy":
                if isinstance(inst[2], str) and inst[2] not in types:
                    rest.append((v, ty, inst))
                    continue
                ty = value_type(inst[2], types)
            if types.setdefault(v, ty) != ty:
                raise ValueError(f"inconsistent type of {v}")
        if len(rest) == len(pending):
            raise ValueError("cannot infer local types")
        pending = rest
    return types


class Builder:
    def __init__(self, fn, blocks):
        self.original = original_types(fn, blocks)
        self.ir = SSA({b: [] for b in blocks}, {b: {} for b in blocks}, dict(fn.params))
        self.count = {}

    def fresh(self, v):
        self.count[v] = self.count.get(v, 0) + 1
        name = f"{v}.{self.count[v]}"
        if name in self.ir.types:
            raise ValueError("input names must not contain version suffixes")
        self.ir.types[name] = self.original[v]
        return name


def rename_instruction(inst, read, write):
    """Call read on ALL operands before writing the result, even for x = x + 1."""
    inputs = [read(x) if isinstance(x, str) else x for x in operands(inst)]
    op = inst[0]
    if op == "jump":
        return inst
    if op == "br":
        return (op, *inputs, *inst[2:])
    if op in ("ret", "store"):
        return (op, *inputs)
    dest = write(inst[1])
    if op == "invoke":
        return (op, dest, inst[2], *inputs)
    return (op, dest, *inputs)


def verify(fn, ir):
    """Check a produced function independently of its construction order."""
    blocks, pred, _ = cfg(ir.graph)
    if blocks.keys() != ir.graph.keys() or ir.phis.keys() != blocks.keys():
        raise ValueError("unreachable code or missing phi table")
    dom, _, _ = dominance(blocks)
    locations = {}

    def define(name, b, pos):
        if not isinstance(name, str) or name in locations:
            raise ValueError(f"duplicate or invalid definition {name}")
        if ir.types.get(name) not in ("i32", "bool", "[i32]", "place"):
            raise ValueError(f"untyped definition {name}")
        locations[name] = (b, pos)

    for v, ty in fn.params.items():
        define(v, "A", -2)
        if ir.types[v] != ty:
            raise ValueError("parameter type changed")
    for b, code in blocks.items():
        for dest in ir.phis[b]:
            define(dest, b, -1)
        for i, inst in enumerate(code):
            if len(inst) != rule(inst, fn)[0]:
                raise ValueError(f"wrong arity: {inst}")
            if rule(inst, fn)[2] is not None:
                define(inst[1], b, i)
    if ir.types.keys() != locations.keys():
        raise ValueError("type table and definitions disagree")

    def check_use(v, b, pos):
        if v not in locations:
            raise ValueError(f"undefined {v}")
        d, index = locations[v]
        if d not in dom[b] or (d == b and index >= pos):
            raise ValueError(f"{v} unavailable at {b}:{pos}")

    for b, code in blocks.items():
        for dest, incoming in ir.phis[b].items():
            if not pred[b] or set(incoming) != set(pred[b]):
                raise ValueError(f"wrong incoming edges at {b}")
            for p, arg in incoming.items():
                if isinstance(arg, str):
                    check_use(arg, p, len(blocks[p]) - 1)
                if value_type(arg, ir.types) != ir.types[dest]:
                    raise ValueError(f"phi type mismatch at {b}")
        for i, inst in enumerate(code):
            for v in uses(inst):
                check_use(v, b, i)
            actual = tuple(value_type(x, ir.types) for x in operands(inst))
            _, expected, result = rule(inst, fn)
            if expected is not None and actual != expected:
                raise ValueError(f"input type mismatch {inst}")
            if result == "copy":
                result = actual[0]
            if result and ir.types[inst[1]] != result:
                raise ValueError(f"result type mismatch {inst}")


def dump(ir):
    for b, code in ir.graph.items():
        print(b)
        for v, args in ir.phis[b].items():
            print(" ", v, "= phi", *(f"[{x}, {p}]" for p, x in sorted(args.items())))
        for inst in code:
            print(" ", *inst)


def run(module, name, *args):
    functions = {key: body.graph for key, body in module.items()}
    tables = {key: body.phis for key, body in module.items()}
    return paths.run(functions[name], functions=functions, phis=tables[name],
                     function_phis=tables, **{f"v{i}": x for i, x in enumerate(args)})
