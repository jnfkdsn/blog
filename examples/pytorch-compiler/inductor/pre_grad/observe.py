"""Apply real Pre-grad rules, save before/after FX, and check numerical results.

Default runs are CPU rule experiments. These execute the transformed FX graphs;
benchmark.py separately compiles selected pairs through the GPU backend.
"""
import argparse
import copy
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from torch.fx import Interpreter, symbolic_trace
from torch._inductor import config
from torch._inductor.fx_passes import pre_grad
from torch._inductor.fx_passes.group_batch_fusion import group_batch_fusion_passes
from torch._inductor.fx_passes.split_cat import PRE_GRAD_PATTERNS
from torch._inductor.pattern_matcher import stable_topological_sort

from models import ConvBN, DependentLinears, LinearBranches, NestedSplits, SplitRoundtrip

ROOT = Path(__file__).resolve().parent


class ExampleValues(Interpreter):
    """Supply the example_value metadata consumed by these real rules.

    Small CPU examples execute once here. Dynamo normally supplies metadata
    during tracing, often using FakeTensor rather than computing real values.
    """
    def run_node(self, node):
        result = super().run_node(node)
        node.meta["example_value"] = result
        return result


def prepare(model, inputs):
    gm = symbolic_trace(copy.deepcopy(model))
    # Metadata propagation must not advance state such as BN running statistics.
    state = copy.deepcopy(gm.state_dict())
    with torch.no_grad():
        ExampleValues(gm).run(*inputs)
    gm.load_state_dict(state)
    return gm


def finish(gm):
    stable_topological_sort(gm.graph)
    gm.graph.lint()
    gm.recompile()


def target_counts(gm):
    result = Counter()
    for node in gm.graph.nodes:
        if node.op == "call_function":
            result[getattr(node.target, "__name__", str(node.target))] += 1
        elif node.op == "call_method":
            result[str(node.target)] += 1
        elif node.op == "call_module":
            result[type(gm.get_submodule(node.target)).__name__] += 1
    return dict(result)


def transform(gm, kind, *, min_branches=2, inputs=()):
    pre_grad.lazy_init()
    steps = [("before", gm.code)]

    def snapshot(label):
        finish(gm)
        steps.append((label, gm.code))

    with torch.no_grad(), config.patch(freezing=False):
        if kind == "stage":
            with config.patch(pre_grad_fusion_options={
                "normalization_pass": {}, "split_cat_pass": {}
            }):
                gm = pre_grad.pre_grad_passes(gm, inputs)
            snapshot("pre_grad_passes")
        elif kind == "split":
            # The failed order is an observation, not the result passed onward.
            wrong_order = copy.deepcopy(gm)
            PRE_GRAD_PATTERNS["split_cat_pass"].apply(wrong_order.graph)
            finish(wrong_order)
            steps.append(("split_cat_before_normalization", wrong_order.code))
            PRE_GRAD_PATTERNS["normalization_pass"].apply(gm.graph)
            snapshot("normalized")
            PRE_GRAD_PATTERNS["split_cat_pass"].apply(gm.graph)
            snapshot("split_cat")
        elif kind == "nested":
            PRE_GRAD_PATTERNS["normalization_pass"].apply(gm.graph)
            snapshot("normalized")
            PRE_GRAD_PATTERNS["merge_splits_pass"].apply(gm.graph)
            snapshot("merged_splits")
        elif kind == "conv":
            with config.patch(efficient_conv_bn_eval_fx_passes=True):
                pre_grad.efficient_conv_bn_eval_pass.apply(gm.graph)
            snapshot("efficient_conv_bn")
        elif kind == "frozen":
            # fuse_fx selects its fixed-parameter ConvBN path on CPU/no_grad.
            with config.patch(freezing=True, pre_grad_fusion_options={}):
                gm = pre_grad.pre_grad_passes(gm, inputs)
            snapshot("frozen_parameters")
        else:
            rule = "batch_linear_lhs" if kind == "lhs" else "batch_linear"
            group_batch_fusion_passes(gm.graph, fusion_options={
                rule: {"min_fuse_set_size": min_branches}
            })
            snapshot(rule)
    return gm, steps


def cases():
    x = torch.randn(2, 12)
    conv_x = torch.randn(2, 8, 12, 12)
    return {
        "split_ordered": (SplitRoundtrip(), (x,), "split"),
        "stage_ordered": (SplitRoundtrip(), (x,), "stage"),
        "split_reversed": (SplitRoundtrip((2, 1, 0)), (x,), "split"),
        "split_shared": (SplitRoundtrip(keep_first=True), (x,), "split"),
        "nested_splits": (NestedSplits(), (x,), "nested"),
        "conv_eval": (ConvBN().eval(), (conv_x,), "conv"),
        "conv_extra": (ConvBN(keep_conv=True).eval(), (conv_x,), "conv"),
        "conv_train": (ConvBN().train(), (conv_x,), "conv"),
        "conv_frozen": (ConvBN().eval(), (conv_x,), "frozen"),
        "batch_equal": (LinearBranches(), ([torch.randn(4, 8) for _ in range(3)],), "batch"),
        "batch_mismatch": (LinearBranches((16, 12)), ([torch.randn(4, 8) for _ in range(2)],), "batch"),
        "batch_dependent": (DependentLinears(), (torch.randn(4, 8),), "batch"),
        "batch_lhs": (LinearBranches((8, 12, 16), shared_input=True), ([torch.randn(4, 8)],), "lhs"),
    }


def check_numerics(before, after, inputs):
    # Repeated values at fixed shapes also test that the rewrite uses current inputs.
    from torch.utils._pytree import tree_map
    with torch.no_grad():
        for scale in (1.0, -0.5, 2.0):
            args = tree_map(lambda x: x * scale if isinstance(x, torch.Tensor) else x, inputs)
            lhs, rhs = copy.deepcopy(before), copy.deepcopy(after)
            torch.testing.assert_close(lhs(*args), rhs(*args), atol=2e-5, rtol=2e-4)
            # Mutation of BN running statistics is observable too.
            for name, buffer in lhs.named_buffers():
                other = dict(rhs.named_buffers()).get(name)
                if other is not None:
                    torch.testing.assert_close(buffer, other)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--min-branches", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    available = cases()
    selected = args.cases or list(available)
    if set(selected) - available.keys():
        parser.error(f"Choose from: {', '.join(available)}")
    out = args.out or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=True)
    report = {"torch": torch.__version__, "torch_commit": torch.version.git_version,
              "device": "cpu", "mode": "selected upstream FX rules",
              "min_branches": args.min_branches, "cases": {}}
    for name in selected:
        model, inputs, kind = available[name]
        gm = prepare(model, inputs)
        before = copy.deepcopy(gm)
        gm, steps = transform(gm, kind, min_branches=args.min_branches, inputs=inputs)
        check_numerics(before, gm, inputs)
        result = {"before": target_counts(before), "after": target_counts(gm),
                  "numerics": "passed: 3 input value sets", "changed": before.code != gm.code}
        report["cases"][name] = result
        (out / f"{name}.txt").write_text("\n".join(f"## {label}\n{code}" for label, code in steps))
        print(f"\n{name}: {result['before']} -> {result['after']}")
        print(gm.code)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nGraphs and report: {out}")


if __name__ == "__main__":
    main()
