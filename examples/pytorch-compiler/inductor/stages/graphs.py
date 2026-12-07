"""Small, inspectable experiments for the AOT and Post-grad chapters.

Run from blog/: python examples/pytorch-compiler/inductor/stages/graphs.py all
Each case writes the actual FX graphs and checks values on three inputs.
"""
from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

import torch
from functorch.compile import make_boxed_func
from torch._functorch.aot_autograd import aot_function
from torch._functorch.partitioners import default_partition, min_cut_rematerialization_partition
from torch._inductor.fx_passes.joint_graph import constant_fold_uniform_value
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes.post_grad import remove_noop_ops, reorder_for_locality
from torch._inductor.fx_passes.reinplace import reinplace_inplaceable_ops
from torch._inductor.fx_utils import FakeTensorUpdater
from torch._inductor.pattern_matcher import (
    CallFunction, KeywordArg, PatternMatcherPass, register_graph_pattern,
)
from torch.fx.experimental.proxy_tensor import make_fx

ROOT = Path(__file__).resolve().parent
aten = torch.ops.aten


def full_constant(x):
    c = torch.full((4,), 2.0)
    return x + c * 3


def runtime_value(x):
    return x + x * 3


def clone_internal(x):
    return x.clone().sin()


def clone_output(x):
    return x.clone(), x


def index_local(x, idx, src):
    base = x + 1
    return base.index_put((idx,), src)


def index_live(x, idx, src):
    base = x + 1
    updated = base.index_put((idx,), src)
    return updated, base.sin()


def index_input(x, idx, src):
    return x.index_put((idx,), src)


def index_mutating(x, idx, src):
    x.index_put_((idx,), src)
    return x.sin()


def sums(x, w1, w2):
    a = x @ w1
    b = x @ w2
    return a.sum(), b.sum()


def double_relu(x):
    return x.relu().relu() * 2


def double_relu_shared(x):
    a = x.relu()
    return a.relu() * 2, a.sin()


def relu_pass():
    patterns = PatternMatcherPass(pass_name="chapter_double_relu")

    @register_graph_pattern(
        CallFunction(aten.relu.default, CallFunction(aten.relu.default, KeywordArg("x"))),
        pass_dict=patterns,
        extra_check=lambda m: m.kwargs["x"].meta["val"].dtype == torch.float32,
    )
    def replace(match, x):
        match.replace_by_example(lambda a: torch.relu(a), [x])

    return patterns


def finish(gm):
    gm.graph.eliminate_dead_code()
    gm.graph.lint()
    gm.recompile()


def compare_case(out, name, fn, make_args, transform, *, functionalize=False):
    trace_fn = torch.func.functionalize(fn) if functionalize else fn
    original = make_fx(trace_fn)(*make_args(0))
    changed = copy.deepcopy(original)
    transform(changed)
    finish(changed)
    (out / f"{name}_before.py").write_text(original.code)
    (out / f"{name}_after.py").write_text(changed.code)
    for seed in range(3):
        args1, args2 = make_args(seed), make_args(seed)
        expected, actual = original(*args1), changed(*args2)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(args1, args2):
            torch.testing.assert_close(a, b)
        if name == "clone_output":
            assert actual[0].data_ptr() != actual[1].data_ptr()
            actual[0].add_(9)
            torch.testing.assert_close(actual[1], args2[0])
    before = [str(n.target) for n in original.graph.nodes if n.op == "call_function"]
    after = [str(n.target) for n in changed.graph.nodes if n.op == "call_function"]
    return {"case": name, "before": before, "after": after, "value_checks": 3}


def vector_args(seed):
    return (torch.randn(4, generator=torch.Generator().manual_seed(seed)),)


def index_args(seed):
    x, = vector_args(seed)
    return x, torch.tensor([0, 2]), torch.tensor([3.0, 7.0])


def matrix_args(seed):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(4, 4, generator=g) for _ in range(3))


def partition_case(out, name, partition, *, return_activation=False):
    captured = {}

    def compiler(which):
        def compile_graph(gm, example_inputs):
            captured[which] = gm.code
            (out / f"{name}_{which}.py").write_text(gm.code)
            return make_boxed_func(gm.forward)
        return compile_graph

    def fn(x):
        s = x.sigmoid()
        return (s.sum(), s) if return_activation else s.sum()

    compiled = aot_function(fn, fw_compiler=compiler("fw"), bw_compiler=compiler("bw"),
                            partition_fn=partition, decompositions=select_decomp_table())
    for seed in range(3):
        x = vector_args(seed)[0].requires_grad_()
        y = x.detach().clone().requires_grad_()
        result, ref = compiled(x), fn(y)
        torch.testing.assert_close(result, ref)
        loss = result[0] if return_activation else result
        ref_loss = ref[0] if return_activation else ref
        loss.backward()
        ref_loss.backward()
        torch.testing.assert_close(x.grad, y.grad)
    return {"case": name, "forward": captured["fw"], "backward": captured["bw"],
            "value_and_gradient_checks": 3}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["aot", "post", "all"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=True)
    report = {"torch": torch.__version__, "commit": torch.version.git_version,
              "device": "cpu", "cases": []}
    rows = report["cases"]
    if args.group in ("all", "aot"):
        for name, fn in [("constant", full_constant), ("runtime", runtime_value)]:
            rows.append(compare_case(out, name, fn, vector_args, constant_fold_uniform_value))
        rows.append(partition_case(out, "save_sigmoid", default_partition))
        rows.append(partition_case(out, "recompute_sigmoid", min_cut_rematerialization_partition))
        rows.append(partition_case(out, "returned_sigmoid", min_cut_rematerialization_partition,
                                   return_activation=True))
    if args.group in ("all", "post"):
        for name, fn in [("clone_internal", clone_internal), ("clone_output", clone_output)]:
            rows.append(compare_case(out, name, fn, vector_args,
                                     lambda gm: remove_noop_ops(gm.graph)))
        for name, fn in [("index_local", index_local), ("index_live", index_live),
                         ("index_input", index_input), ("index_mutating", index_mutating)]:
            rows.append(compare_case(out, name, fn, index_args,
                lambda gm: reinplace_inplaceable_ops(FakeTensorUpdater(gm), gm.graph),
                functionalize=True))
        rows.append(compare_case(out, "locality", sums, matrix_args,
                                 lambda gm: reorder_for_locality(gm.graph)))
        for name, fn in [("double_relu", double_relu), ("double_relu_shared", double_relu_shared)]:
            rows.append(compare_case(out, name, fn, vector_args,
                                     lambda gm: relu_pass().apply(gm.graph)))
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for row in rows:
        if "before" in row:
            print(row["case"], ":", row["before"], "->", row["after"])
        else:
            print(row["case"], ": forward/backward captured; values and gradients checked")
    print("Results:", out)


if __name__ == "__main__":
    main()
