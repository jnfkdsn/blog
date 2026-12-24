"""Chapter 9. Make an FX submodule, inspect its output order, and actually call it."""
import torch
from torch.fx import symbolic_trace
from torch.fx.passes.utils.fuser_utils import fuse_by_partitions, validate_partition
from fx_shift import single, pair, Interval, fits, rewrite


def extract(fn, indices):
    return group(symbolic_trace(fn), indices)


def group(module, indices):
    ops = [n for n in module.graph.nodes if n.op in ("call_method", "call_function")]
    nodes = [ops[i] for i in indices]
    if not validate_partition(nodes):
        return None
    fuse_by_partitions(module, [dict.fromkeys(nodes)])
    module.graph.lint()
    module.recompile()
    return module


def after_rewrite():
    # A fixed invocation. Switch back to row offsets, not the column bias.
    x = torch.tensor([[0., 1.], [1., 0.]])
    c = torch.tensor([[3.], [-2.]])
    scores, offsets = Interval(0, 1), Interval(-2, 3)
    assert fits(x, (2, 2), scores) and fits(c, (2, 1), offsets)
    original = symbolic_trace(pair)
    assert group(original, (0, 2)) is None
    changed = rewrite(original, (2, 2), (2, 1), scores, offsets)
    assert changed is not None
    print("\npair, row offsets, add and sub: cycle before rewrite")
    print(changed.code.strip())
    grouped = group(changed, (0, 2))
    assert grouped is not None
    print(grouped.fused_0.code.strip())
    print(grouped.code.strip())
    expected = original(x, c)
    actual = grouped(x, c)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print("after rewrite y, t", *(z.tolist() for z in actual))
    actual[0][0, 0] = 99
    assert torch.equal(actual[1], expected[1])


if __name__ == "__main__":
    print(torch.__version__, "CPU")
    x = torch.tensor([[2., -1., 3.], [3., 0., -4.]])
    b = torch.tensor([1., 0., -2.])
    for fn in (single, pair):
        for indices in ((0, 2), (1, 2), (0, 1, 2)):
            print("\n", fn.__name__, indices)
            gm = extract(fn, indices)
            if gm is None:
                print("cycle")
                continue
            print(gm.fused_0.code.strip())
            print(gm.code.strip())
            seen = []
            hook = gm.fused_0.register_forward_hook(lambda mod, args, out: seen.append(out))
            actual = gm(x, b)
            hook.remove()
            assert len(seen) == 1
            expected = fn(x, b)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            if fn is pair:
                print("caller y, t", *(z[0].tolist() for z in actual))
                actual[0][0, 0] = 99
                assert torch.equal(actual[1], expected[1])
            else:
                print("caller y", actual[0].tolist())
    after_rewrite()
