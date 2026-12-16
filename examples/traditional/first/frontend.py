"""Read a source file, inspect its representation or run the Chapters 5–8 language."""
import argparse
from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import unicodedata

import tree
import lower
import paths
from syntax import Parser, Diagnostic, POWER


class Source:
    def __init__(self, text):
        self.text = text
        self.lines = [0] + [i+1 for i, c in enumerate(text) if c == "\n"]

    def line(self, offset):
        return bisect_right(self.lines, offset)

    def diagnostic(self, d):
        line = self.line(d.start)
        begin = self.lines[line-1]
        end = self.text.find("\n", begin)
        if end < 0:
            end = len(self.text)
        # Columns count code points. Underlining uses approximate terminal widths.
        def width(s):
            return sum(0 if unicodedata.combining(c) else
                       2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)
        row = self.text[begin:end].rstrip("\r").expandtabs(4)
        left = width(self.text[begin:d.start].expandtabs(4))
        right = width(self.text[begin:min(d.end, end)].expandtabs(4))
        marker = " " * left + "^" * max(1, right-left)
        return f"{line}:{d.start-begin+1}  {d.message}\n{row}\n{marker}"

    def locate(self, node, value):
        return tree.Located(value, self.line(node.start), (node.start, node.end))

    def reject(self, node, message):
        raise tree.BindingError(self.line(node.start), (node.start, node.end), message)

    def expression(self, node):
        """Adapt the unbound AST to tree.bind. Keep operands in source order."""
        kind, args = node.kind, node.children
        if kind == "group":
            return self.expression(args[0])
        if kind == "id":
            value = node.text
        elif kind in ("true", "false"):
            value = kind == "true"
        elif kind == "num" or (kind == "neg" and args[0].kind == "num"):
            literal = node if kind == "num" else args[0]
            digits = literal.text.lstrip("0") or "0"
            if len(digits) > 10:
                self.reject(node, "literal out of range")
            value = int(digits) * (-1 if kind == "neg" else 1)
        elif kind == "neg":
            value = ("-", 0, self.expression(args[0]))
        elif kind in POWER or kind == "element":
            value = (kind, self.expression(args[0]), self.expression(args[1]))
        elif kind == "call":
            value = ("call", self.locate(args[0], args[0].text), *map(self.expression, args[1:]))
        else:
            self.reject(node, "无法执行此表达式")
        return self.locate(node, value)

    def block(self, body):
        result = []
        for stmt in body.children:
            k, args = stmt.kind, stmt.children
            if k in ("if", "while"):
                parts = [self.expression(args[0]), *map(self.block, args[1:])]
            elif k == "store":
                parts = [self.expression(args[0]), self.expression(args[1])]
            elif k in ("var", "assign"):
                parts = [self.locate(args[0], args[0].text), self.expression(args[-1])]
                if k == "var":
                    parts.append(args[1].text)
            elif k in ("return", "discard"):
                parts = [self.expression(args[0])]
            elif k in ("break", "continue"):
                parts = []
            else:
                self.reject(stmt, "无法执行此语句")
            result.append(self.locate(stmt, (self.line(stmt.start), k, *parts)))
        return result

    def bind(self, module):
        self.signatures = {"outside": tree.HOST}
        definitions, seen = {}, set()
        for fn in module.children:
            name, *tail = fn.children
            if name.text in seen:
                self.reject(name, "重复的函数名")
            seen.add(name.text)
            body = tail.pop() if fn.kind == "fn" else None
            ret = tail.pop().text
            params = {}
            for param in tail:
                ident, ty = param.children
                if ident.text in params:
                    self.reject(ident, "重复的形参名")
                params[ident.text] = ty.text
            sig = tree.Signature(tuple(params.values()), ret)
            if body is None:
                if name.text != "outside" or sig != tree.HOST:
                    self.reject(fn, "执行器只提供 outside(i32) -> i32")
                continue
            if name.text == "outside":
                self.reject(name, "outside 保留给宿主")
            self.signatures[name.text] = sig
            definitions[name.text] = (tuple(params.items()), body)

        result = {}
        for name, (params, body) in definitions.items():
            code = tree.bind(self.block(body), params, self.signatures[name].result, self.signatures)
            if tree.falls_through(code):
                pos = body.end - 1
                raise tree.BindingError(self.line(pos), (pos, pos + 1), f"missing return in {name}")
            result[name] = code
        return result


def compile_text(text):
    source = Source(text)
    parser = Parser(text)
    module = parser.file()
    if parser.errors:
        return {}, parser.errors
    try:
        return source.bind(module), []
    except tree.BindingError as e:
        return {}, [Diagnostic(*e.span, e.message)]


@dataclass(frozen=True)
class View:
    """A borrowed, contiguous window. Host indices and lengths count elements."""
    cells: list
    start: int
    length: int

    def __post_init__(self):
        if type(self.start) is not int or type(self.length) is not int or not (
                0 <= self.start <= self.start + self.length <= len(self.cells)):
            raise ValueError("视图超出宿主数组范围")


def integer(arg):
    unsigned = arg.removeprefix("-")
    if not unsigned.isascii() or not unsigned.isdecimal():
        raise ValueError(f"需要 i32 整数，收到 {arg!r}")
    digits = unsigned.lstrip("0") or "0"
    if len(digits) <= 10:
        number = int(digits) * (-1 if arg[0] == "-" else 1)
        if -(2**31) <= number < 2**31:
            return number
    raise ValueError("整数超出 i32 范围")


def argument(ty, arg, cells):
    if ty == "bool" and arg in ("true", "false"):
        return arg == "true"
    if ty == "i32":
        return integer(arg)
    if ty == "[i32]":
        if cells is None:
            raise ValueError("数组参数需要 --memory")
        if arg.count(":") != 1:
            raise ValueError("视图写作 起点:长度")
        start, length = arg.split(":")
        return View(cells, integer(start), integer(length))
    raise ValueError(f"需要 {ty}，收到 {arg!r}")


def compare(functions, graphs, name, inputs, cells):
    # Copy a whole invocation at a time. Copying each view separately breaks aliases.
    actuals, memory = deepcopy((inputs, cells))
    result, calls = tree.run(functions[name], *actuals, functions=functions)
    actuals, other = deepcopy((inputs, cells))
    initial = {f"v{i}": arg for i, arg in enumerate(actuals)}
    value, log, _ = paths.run(graphs[name], functions=graphs, **initial)
    if type(value) is not type(result) or (value, log, other) != (result, calls, memory):
        raise AssertionError((name, (value, log, other), (result, calls, memory)))
    return result, calls, memory


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--tokens", action="store_true")
    mode.add_argument("--ast", action="store_true")
    mode.add_argument("--cfg", action="store_true", help="print ordinary basic blocks")
    mode.add_argument("--run", nargs="*", metavar="ARG")
    ap.add_argument("--entry", help="select one function for --cfg or --run")
    ap.add_argument("--memory", help="shared i32 cells, e.g. 3,11,9,5 (view arguments: start:length)")
    args = ap.parse_args()
    if args.entry is not None and args.run is None and not args.cfg:
        ap.error("--entry 需要与 --run 或 --cfg 一起使用")
    if args.memory is not None and args.run is None:
        ap.error("--memory 需要与 --run 一起使用")
    try:
        text = args.path.read_bytes().decode("utf-8")
    except (UnicodeError, OSError) as e:
        ap.error(str(e))
    source = Source(text)
    parser = Parser(text)
    if args.tokens:
        for t in parser.tokens:
            print(t)
        return int(any(t.kind == "bad" for t in parser.tokens))
    module = parser.file()
    if args.ast:
        print(module.show())
    if parser.errors:
        for d in parser.errors:
            print(source.diagnostic(d))
        return 1
    if args.ast:
        return 0
    try:
        functions = source.bind(module)
    except tree.BindingError as e:
        print(source.diagnostic(Diagnostic(*e.span, e.message)))
        return 1
    if args.run is None and not args.cfg:
        for name, code in functions.items():
            print(name, code)
        return 0
    entries = [args.entry] if args.entry is not None else list(functions)
    if not entries or entries[0] not in functions:
        ap.error("没有可执行的入口函数")
    graphs = {name: lower.lower(code) for name, code in functions.items()}
    if args.cfg:
        for name in entries:
            print(name)
            for label, block in graphs[name].items():
                print(label + ":")
                for inst in block:
                    print("  ", *inst)
        return 0
    inputs = []
    try:
        cells = None
        if args.memory is not None:
            cells = [integer(s) for s in args.memory.split(",")] if args.memory else []
        for name in entries:
            types = source.signatures[name].params
            if len(args.run) != len(types):
                ap.error(f"{name} 需要 {len(types)} 个实参，可用 --entry 选择单一入口")
            inputs.append([argument(ty, arg, cells) for ty, arg in zip(types, args.run)])
    except ValueError as error:
        ap.error(str(error))
    for name, values in zip(entries, inputs):
        result, events, memory = compare(functions, graphs, name, values, cells)
        final = "" if memory is None else f"  memory={memory}"
        print(f"{name}({', '.join(args.run)})  result={result}  calls={events}{final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
