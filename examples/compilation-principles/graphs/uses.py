"""PyTorch 2.7.1 CPU. inspect() assumes the argument layout of single and pair."""
import torch
from torch.fx import symbolic_trace


def single(x):
    t = x * 2
    z = t + t
    return z


def pair(x):
    t = x * 2
    z = t + t
    return z, t


def inspect(fn, change_second):
    program = symbolic_trace(fn)
    x, t, z, output = program.graph.nodes
    if change_second:
        z.args = (t, x)
        # Graph and Python code have different lifetimes.
        before = program(torch.tensor([3, 5], dtype=torch.int32))
        assert (before[0] if fn is pair else before).tolist() == [12, 20]
        program.graph.lint()
        program.recompile()
    positions = [f"add[{i}]" for i, arg in enumerate(z.args) if arg is t]
    outputs = output.args[0]
    if isinstance(outputs, tuple):
        positions += [f"return[{i}]" for i, arg in enumerate(outputs) if arg is t]
    result = program(torch.tensor([3, 5], dtype=torch.int32))
    print(fn.__name__, "t+x" if change_second else "t+t")
    print("  t.users:", [user.name for user in t.users])
    print("  positions:", positions)
    print("  add inputs:", [arg.name for arg in z.args])
    vector = result[0] if fn is pair else result
    if change_second:
        print("  before recompile:", (before[0] if fn is pair else before).tolist())
    print("  z:", vector.tolist())
    assert vector.tolist() == ([9, 15] if change_second else [12, 20])
    assert set(t.users) == ({z, output} if fn is pair else {z})
    assert len(positions) == 2 - int(change_second) + int(fn is pair)
    if fn is pair:
        assert result[1].tolist() == [6, 10]
    if fn is pair and not change_second:
        print(program.graph)
        # Contrast the edit above with replacing all matches in one node.
        z.replace_input_with(t, x)
        program.graph.lint()
        program.recompile()
        changed = program(torch.tensor([3, 5], dtype=torch.int32))
        print("  replace all inputs in add:", [v.tolist() for v in changed])
        assert z.args == (x, x) and set(t.users) == {output}
        assert [v.tolist() for v in changed] == [[6, 10], [6, 10]]


def layer_uses():
    from layer import A, B, BIAS, W, build
    from returns import single as predict, with_bias

    for fn in (predict, with_bias):
        program = symbolic_trace(fn)
        score = next(n for n in program.graph.nodes if n.name == "add")
        print(fn.__name__, "score users", [n.name for n in score.users])
        print(program.code.strip())
        loop = build(2, 3, 2, both=fn is with_bias)
        for label, batch in (("A", A), ("B", B)):
            args = [torch.tensor(data, dtype=torch.float32) for data in (batch, W, BIAS)]
            result = program(*args)
            actual = tuple(t.tolist() for t in result) if isinstance(result, tuple) else result.tolist()
            assert actual == loop(batch, W, BIAS)
            print(label, actual)


if __name__ == "__main__":
    print("torch", torch.__version__, "cpu")
    for fn in (single, pair):
        for change_second in (False, True):
            inspect(fn, change_second)
    layer_uses()
