"""Compare mark.toy with controlled errors in the CFG and in the shared frontend."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from toycc.interpreter import View
from toycc.frontend.source import compile_text
from toycc.ir import lower
from toycc.ir import paths
from toycc.frontend import tree


def build():
    text = (Path(__file__).resolve().parents[1] / "programs/mark.toy").read_bytes().decode("utf-8")
    functions, errors = compile_text(text)
    if errors:
        raise ValueError(errors)
    body = functions["mark"]
    return body, lower.lower(body)


def variant(graph, *, header=False, saved=False):
    """Change only where the final subtraction gets its operands."""
    copy = deepcopy(graph)
    if copy["B1"][0] != ("lt", "t2", "v4", "v2") or copy["B3"][-2] != ("sub", "t9", "v4", "t8"):
        raise ValueError("Inspect mark's CFG before changing its operands.")
    if header:
        copy["B1"].insert(0, ("set", "head", "v4"))
    copy["B3"][-2] = ("sub", "t9", "head" if header else "v4", "v3" if saved else "t8")
    lower.check(copy)
    return copy


def wrong_binding(body):
    """Model an error before the interpreter and lowerer receive their shared input."""
    ret = body[-1]
    sub, = ret.args
    left, right = sub.args
    if left.op != "read" or left.args != (4,) or body[0].args[0] != 3:
        raise ValueError("Check the declarations in mark.toy.")
    changed = replace(sub, args=(replace(left, args=(3,)), right))
    return [*body[:-1], replace(ret, args=(changed,))]


def execute(body, graph, cells, a, b, n):
    # Keep each pair of views on the same array, with a fresh array for each run.
    left, right = list(cells), list(cells)
    expected, log = tree.run(body, View(left, *a), View(left, *b), n)
    actual, calls, path = paths.run(graph, v0=View(right, *a), v1=View(right, *b), v2=n)
    return (expected, log, left), (actual, calls, right), path


def show(node, indent=0):
    # The final expression has only expression nodes and scalar operands.
    children = [a for a in node.args if isinstance(a, tree.Node)]
    label = " ".join([node.op, *(str(a) for a in node.args if not isinstance(a, tree.Node))])
    print("  " * indent + f"{label} : {node.ty}  {node.span}")
    for child in children:
        show(child, indent + 1)


def main():
    body, graph = build()
    show(body[-1].args[0])
    variants = [
        ("CFG", graph),
        ("head", variant(graph, header=True)),
        ("saved", variant(graph, saved=True)),
        ("both", variant(graph, header=True, saved=True)),
    ]
    for b, n in [((0, 1), 3), ((1, 1), 3), ((1, 0), 3), ((0, 1), 0)]:
        print(f"\na=0:1 b={b[0]}:{b[1]} n={n} memory=[1, 99]")
        for name, version in variants:
            tree_result, actual, path = execute(body, version, [1, 99], (0, 1), b, n)
            if name == "CFG":
                if actual != tree_result:
                    raise AssertionError((actual, tree_result))
                print("->".join(path))
                print("tree ", tree_result)
            print(f"{name:5}", actual, "DIFF" if actual != tree_result else "same")
    wrong = wrong_binding(body)
    print("\nChanged binding of i in return (b=1:1, n=3)")
    show(wrong[-1].args[0])
    left, right, _ = execute(wrong, lower.lower(wrong), [1, 99], (0, 1), (1, 1), 3)
    print("tree ", left)
    print("CFG  ", right)


if __name__ == "__main__":
    main()
