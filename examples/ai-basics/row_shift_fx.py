"""A deliberately small FX pass with an explicit input contract. CPU, eager FX.

Only the pure functions created below are accepted. The caller supplies ordinary,
unnamed dense tensors, with standard PyTorch operations and no dispatch overrides.
"""
import operator
from itertools import product
import platform
import warnings

import torch
from torch.fx import symbolic_trace


def program(outputs="y", axis=1, keep=True):
    def run(x, b):
        t = x + b
        m = torch.amax(t, dim=axis, keepdim=keep)
        y = t - m
        if outputs == "t":
            return y, t
        if outputs == "m":
            return y, m
        return y
    return run


def specialize(gm):
    """Build the row-shift fast path, to be called only through the guard below."""
    nodes = list(gm.graph.nodes)
    if len(nodes) != 6:
        return False
    x, b, t, m, y, out = nodes
    if [n.op for n in nodes] != (["placeholder"] * 2 + ["call_function"] * 3 + ["output"]):
        return False
    if t.target is not operator.add or t.args != (x, b) or t.kwargs:
        return False
    if m.target is not torch.amax or m.args != (t,) or m.kwargs != {"dim": 1, "keepdim": True}:
        return False
    if y.target is not operator.sub or y.args != (t, m) or y.kwargs:
        return False
    # m itself changes, so this version refuses to rewrite when it escapes.
    if set(m.users) != {y} or out.args not in ((y,), ((y, t),)):
        return False

    m.replace_input_with(t, x)
    y.replace_input_with(t, x)
    if not t.users:
        gm.graph.erase_node(t)
    gm.graph.lint()
    gm.recompile()
    return True


def eligible(x, b):
    return (x.ndim == 2 and min(x.shape) > 0 and b.shape == (x.shape[0], 1)
            and x.dtype == b.dtype == torch.int16)


def build(source):
    gm = symbolic_trace(source)
    matched = specialize(gm)

    def dispatch(x, b):
        if any(type(v) is not torch.Tensor or v.device.type != "cpu" or v.is_nested
               or v.layout != torch.strided or v.has_names() for v in (x, b)):
            raise TypeError("ordinary unnamed strided CPU tensors required")
        if x.dtype != b.dtype or x.dtype not in (torch.int16, torch.float32):
            raise TypeError("expected both int16 or both float32")
        fast = matched and eligible(x, b)
        # The source contract already widens int16 inputs before either operation.
        # This keeps all intermediate integer results representable in int32.
        args = (x.int(), b.int()) if x.dtype == torch.int16 else (x, b)
        return (gm(*args) if fast else source(*args)), fast

    return gm, matched, dispatch


def check_shared_inputs(gm_t, run_t):
    # b is a view of x. The caller is allowed to edit either returned tensor.
    base = torch.tensor([[-4, 1, 4], [-7, 7, 3]], dtype=torch.int16)
    padded = torch.zeros(2, 6, dtype=base.dtype)
    padded[:, 1::2] = base
    layouts = (base, base.T.contiguous().T, padded[:, 1::2], base[:1].expand(2, 3))

    def observe_inputs(module, args):
        x, b = args
        assert x.dtype == b.dtype == torch.int32
        assert x.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
        print("  FX after widening: stride", x.stride(), "offset", x.storage_offset(),
              "separate inputs")

    for x in layouts:
        b = x[:, :1]
        assert x.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        print("caller: stride", x.stride(), "offset", x.storage_offset(), "shared inputs")
        before = x.clone()
        with gm_t.register_forward_pre_hook(observe_inputs):
            (y, t), fast = run_t(x, b)
        ref_y, ref_t = program("t")(before.int(), before[:, :1].int())
        assert fast and torch.equal(y, ref_y) and torch.equal(t, ref_t)
        assert y.dtype == t.dtype == torch.int32
        # The maximum of each row of x + b is zero, so the values coincide.
        assert torch.equal(y, t)
        for target, other in ((y, t), (t, y)):
            for i, j in product(range(2), range(3)):
                expected = ref_y.clone()
                expected[i, j] = 99
                target[i, j] = 99
                assert torch.equal(target, expected) and torch.equal(other, ref_y)
                assert torch.equal(x, before)
                target[i, j] = ref_y[i, j]
        print("  equal outputs, independent writes")


def check_cse():
    # The two sums agree for every x. Reusing the computed value and giving
    # out the same mutable tensor twice have different effects on the caller.
    x = torch.tensor([1, 2], dtype=torch.int32)
    k = torch.tensor([4, 6], dtype=torch.int32)
    for mode in ("two sums", "return twice", "copy second"):
        a = x + k
        if mode == "two sums":
            b = x + k
        elif mode == "return twice":
            b = a
        else:
            b = a.clone()
        assert torch.equal(a, b)
        a[0] = 99
        assert b[0].item() == (99 if mode == "return twice" else 5)
        print("CSE", mode, "second[0] after first[0] = 99:", b[0].item())


def main():
    print("Python", platform.python_version(), "PyTorch", torch.__version__, torch.version.git_version)
    x = torch.tensor([[4, 1], [-3, 3]], dtype=torch.int16)
    b = torch.tensor([[7], [-2]], dtype=torch.int16)
    print("original", symbolic_trace(program()).code.strip())
    gm, match, run = build(program())
    print("specialized", gm.code.strip())
    assert match and all(n.target is not operator.add for n in gm.graph.nodes)
    y, fast = run(x, b)
    assert fast and y.tolist() == [[0, -3], [-6, 0]]
    print("row bias", y.tolist(), "fast", fast)

    gm_t, match, run_t = build(program("t"))
    (y2, t), fast = run_t(x, b)
    assert match and fast and torch.equal(y2, y)
    assert t.tolist() == [[11, 8], [-5, 1]]
    print("also return t", gm_t.code.strip())
    print("result", y2.tolist(), t.tolist())
    for label, fn in (("m escapes", program("m")), ("wrong axis", program(axis=0)),
                      ("rank changed", program(keep=False))):
        _, match, check = build(fn)
        _, fast = check(x, b)
        assert not match and not fast
        print(label, "matched", match)

    columns = b.T
    plain, fast = run(x, columns)
    wrong = gm(x.int(), columns.int())  # Intentionally bypass the guard.
    assert not fast and not torch.equal(plain, wrong)
    print("column bias", plain.tolist(), "unguarded", wrong.tolist(), "fast", fast)

    xf = torch.tensor([[0., 1.]], dtype=torch.float32)
    bf = torch.tensor([[2.**24]], dtype=torch.float32)
    plain, fast = run(xf, bf)
    wrong = gm(xf, bf)  # Same shape precondition, wrong arithmetic.
    assert not fast and plain.tolist() == [[0., 0.]] and wrong.tolist() == [[-1., 0.]]
    print("f32", plain.tolist(), "unguarded", wrong.tolist(), "fast", fast)
    empty, fast = run(x[:0], b[:0])
    assert not fast and empty.shape == (0, 2)
    try:
        run(x[:, :0], b)
    except IndexError as exc:
        assert "non-zero size" in str(exc)
    else:
        raise AssertionError("the original amax should reject zero width")
    print("empty rows: fallback, shape", tuple(empty.shape), "zero width: original error")

    # The shape and dtype would pass, but removing the add also removes names.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Named tensors .*", category=UserWarning)
        named = b.refine_names("N", "C")
    try:
        program()(x.int(), named.int())
    except RuntimeError as exc:
        assert "aten::amax" in str(exc) and "named tensors" in str(exc)
    else:
        raise AssertionError("expected the PyTorch 2.7.1 named amax restriction")
    wrong = gm(x.int(), named.int())  # The specialized graph ignores b.
    assert torch.equal(y, wrong)
    print("named b: source amax raises, unguarded", wrong.tolist())
    try:
        run(x, named)
    except TypeError as exc:
        assert "unnamed" in str(exc)
        print("out of scope:", exc)
    else:
        raise AssertionError("a named tensor bypassed the input contract")

    # Exhaust every pair of columns and scalar shift on this finite subset.
    choices = [-32768, -1, 0, 1, 32767]
    rows = torch.tensor(list(product(choices, repeat=3)), dtype=torch.int16)
    for check, reference in ((run, program()), (run_t, program("t"))):
        actual, fast = check(rows[:, :2], rows[:, 2:])
        assert fast
        expected = reference(rows[:, :2].int(), rows[:, 2:].int())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(len(rows), "integer rows checked for both outputs, including int16 endpoints")
    check_shared_inputs(gm_t, run_t)
    check_cse()


if __name__ == "__main__":
    main()
