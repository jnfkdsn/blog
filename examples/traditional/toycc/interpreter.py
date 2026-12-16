"""Host arguments and comparison of the tree and CFG interpreters."""
from copy import deepcopy
from dataclasses import dataclass

from toycc.frontend import tree
from toycc.ir import paths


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
