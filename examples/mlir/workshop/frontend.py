"""Export the original toycc binding result. No code generation happens here."""
from dataclasses import dataclass
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TRADITIONAL = HERE.parents[1] / "traditional"
sys.path.insert(0, str(TRADITIONAL))
from toycc.frontend import tree  # noqa: E402
from toycc.frontend.source import Diagnostic, Parser, Source  # noqa: E402

MIN, MAX = -(2**31), 2**31 - 1
SCALAR = tree.Signature(("bool", "i32"), "i32")
ARRAY = tree.Signature(("[i32]", "[i32]", "i32"), "i32")


class Invalid(ValueError):
    """A source diagnostic, even when the erroneous arm is never taken."""


class Unsupported(ValueError):
    """A well-formed input outside the current language subset."""


@dataclass
class Program:
    document: dict
    code: list
    constants: set
    functions: dict

    def inputs(self):
        values = {MIN, MAX, -1, 0, 1, 7, 10, 31, 32}
        for k in self.constants:
            values.update(v for v in (k - 1, k, k + 1) if MIN <= v <= MAX)
        return [(flag, x) for x in sorted(values) for flag in (0, 1)]

    def observe(self, flag, x):
        return tree.run(self.code, bool(flag), x, functions=self.functions)


def bind(text, filename, *, checked=False, views=False, changes=False):
    views = views or changes
    checked = checked or views
    src = Source(text)
    parser = Parser(text)
    module = parser.file()
    if parser.errors:
        raise Invalid("\n".join(src.diagnostic(d) for d in parser.errors))
    try:
        functions = src.bind(module)
    except tree.BindingError as error:
        if error.span is None:
            raise Invalid(str(error)) from error
        raise Invalid(src.diagnostic(Diagnostic(*error.span, error.message))) from error

    if not changes and len(functions) > (2 if checked else 1):
        raise Unsupported("只允许一个入口和至多一个辅助函数" if checked else "需要一个函数定义")
    allowed = (SCALAR, ARRAY) if views else (SCALAR,)
    entries = [n for n in functions if src.signatures[n] in allowed]
    if len(entries) != 1:
        if views:
            raise Unsupported("需要唯一的标量或双视图入口")
        raise Unsupported("需要唯一的 (bool, i32) -> i32 入口")
    entry = entries[0]
    scalar_change = changes and src.signatures[entry] == SCALAR
    if changes and len(functions) > (2 if scalar_change else 3):
        raise Unsupported("标量入口最多一个辅助函数，数组入口最多两个")
    constants = set()
    definitions = []
    for name, code in functions.items():
        sig = src.signatures[name]
        if name != entry and sig != tree.Signature(("i32",), "i32"):
            raise Unsupported("辅助函数签名应为 (i32) -> i32")
        definitions.append(export_function(name, code, sig, constants, checked, entry, views, scalar_change))
    version = 4 if changes else 3 if views else 2 if checked else 1
    document = {"version": version, "source": filename, "entry": entry,
                "functions": definitions}
    return Program(document, functions[entry], constants, functions)


def export_function(name, code, sig, constants, checked, entry, views, scalar_change):
    if not code or code[-1].op != "return":
        raise Unsupported("需要在函数末尾返回一次")
    types = dict(enumerate(sig.params))

    def export(node, in_loop=False):
        op, args = node.op, node.args
        out = {"op": op, "span": list(node.span)}
        if node.ty:
            out["type"] = node.ty
        if op == "const":
            out["value"] = args[0]
            if node.ty == "i32":
                constants.add(args[0])
        elif op == "read":
            out["id"] = args[0]
        elif op == "write":
            ident, rhs = args
            if rhs.ty == "[i32]":
                raise Unsupported(f"第 {node.line} 行视图必须直接来自形参")
            types[ident] = rhs.ty
            out.update(id=ident, rhs=export(rhs))
        elif op == "if":
            out["condition"] = export(args[0])
            out["yes"] = [export(s, in_loop) for s in args[1]]
            out["no"] = [export(s, in_loop) for s in args[2]] if len(args) == 3 else []
        elif views and op == "while":
            if in_loop:
                raise Unsupported(f"第 {node.line} 行暂不支持嵌套循环")
            out["condition"] = export(args[0])
            out["body"] = [export(s, True) for s in args[1]]
        elif views and op in ("addr", "load", "store"):
            out["args"] = [export(v) for v in args]
        elif scalar_change and op in ("&&", "||"):
            out["args"] = [export(v) for v in args]
        elif checked and op == "invoke":
            if name != entry or args[0] == entry:
                raise Unsupported(f"第 {node.line} 行只允许从入口调用辅助函数")
            out.update(callee=args[0], args=[export(v) for v in args[1:]])
        elif op in ("<", ">", "outside", "discard", "return") or (checked and op == "+"):
            if op == "return" and node is not code[-1]:
                raise Unsupported(f"第 {node.line} 行提前返回")
            out["args"] = [export(v) for v in args]
        else:
            raise Unsupported(f"第 {node.line} 行的 {op} 尚未开放")
        return out

    body = [export(stmt) for stmt in code]
    decls = [{"id": i, "type": types[i]} for i in sorted(types)]
    return {"name": name, "params": decls[:len(sig.params)], "result": sig.result,
            "declarations": decls, "body": body}
