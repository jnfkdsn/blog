"""Run the two local implementation exercises without editing installed torch.

Examples (from blog/ in the course environment):
  python examples/pytorch-compiler/inductor/stages/practice.py aot --policy baseline
  python examples/pytorch-compiler/inductor/stages/practice.py aot
  python examples/pytorch-compiler/inductor/stages/practice.py configs
  python examples/pytorch-compiler/inductor/stages/practice.py configs --gpu
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent


def load_policy(kind):
    directory = "solutions" if kind == "reference" else "exercises"
    spec = importlib.util.spec_from_file_location("stage_local_policy", ROOT / directory / "local_policies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def aot_case(out, size, policy):
    import networkx as nx
    from functorch.compile import make_boxed_func
    from torch._functorch.aot_autograd import aot_function
    from torch._functorch.partitioners import min_cut_rematerialization_partition
    from torch._inductor.decomposition import select_decomp_table
    from torch.utils.checkpoint import CheckpointPolicy

    out.mkdir(parents=True, exist_ok=True)
    records, captures, annotations = [], {}, []
    minimum_cut = nx.minimum_cut

    def record_cut(graph, source, sink, *args, **kwargs):
        cost, parts = minimum_cut(graph, source, sink, *args, **kwargs)
        left, right = parts
        edges = []
        for a, b, data in graph.edges(data=True):
            cap = data.get("capacity", math.inf)
            edges.append({"from": a, "to": b,
                          "capacity": cap if math.isfinite(cap) else "inf",
                          "reason": data.get("reason"), "cut": a in left and b in right})
        records.append({"cost": cost, "edges": edges,
                        "saved": [e["from"][:-3] for e in edges if e["cut"]]})
        return cost, parts

    def partition(joint, inputs, **kwargs):
        for node in joint.graph.nodes:
            if policy is not None and policy.should_save_activation(node):
                value = node.meta.get("val")
                assert node.op == "call_function" and node.target == torch.ops.aten.sigmoid.default, (
                    "Only the sigmoid activation belongs to this exercise's save policy")
                assert value.numel() >= 64, "Keep the default policy below 64 elements"
                node.meta["recompute"] = CheckpointPolicy.MUST_SAVE
                annotations.append(node.name)
        (out / "joint.py").write_text(joint.code)
        with patch.object(nx, "minimum_cut", record_cut):
            return min_cut_rematerialization_partition(joint, inputs, **kwargs)

    def compiler(name):
        def capture(gm, _):
            captures[name] = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
            (out / f"{name}.py").write_text(gm.code)
            return make_boxed_func(gm.forward)
        return capture

    def fn(x):
        return x.sigmoid().sum()

    compiled = aot_function(fn, fw_compiler=compiler("forward"), bw_compiler=compiler("backward"),
                            partition_fn=partition, decompositions=select_decomp_table())
    for seed in range(3):
        x = torch.randn(size, generator=torch.Generator().manual_seed(seed), requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()
        actual, expected = compiled(x), fn(ref_x)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(x.grad, ref_x.grad)
    has_sigmoid = "aten.sigmoid.default" in captures["backward"]
    should_save = policy is not None and size >= 64
    assert bool(annotations) == should_save, "Check the activation-size boundary"
    assert has_sigmoid == (not should_save), "The backward graph must reflect the save decision"
    result = {"size": size, "marked": annotations, "backward_contains_sigmoid": has_sigmoid,
              "cuts": records, "ops": captures, "value_and_gradient_checks": 3}
    save_json(out / "report.json", result)
    print(f"N={size}: marked={annotations}, backward sigmoid={has_sigmoid}, saved={[r['saved'] for r in records]}")
    return result


def config_cases(policy):
    from torch._inductor.heuristics.triton_codegen.reduction import ReductionHeuristic
    from torch._inductor.runtime.hints import DeviceProperties, ReductionHint

    heuristic = ReductionHeuristic()
    defaults = heuristic._persistent_xblock_vals()
    candidates = list(defaults) if policy is None else policy.persistent_xblocks(defaults)
    assert defaults == [1, 8, 32, 128], "The supplied default list must stay unchanged"
    expected = defaults if policy is None else [1, 2, 4, 8, 32, 128]
    assert candidates == expected, "Keep the existing candidates and add 2 and 4, sorted and unique"
    # A recorded CUDA device description, not a device allocation or GPU run.
    device = DeviceProperties(type="cuda", index=0, multi_processor_count=24, cc=89,
                              major=8, warp_size=32)
    result = []
    cases = [(4096, 1024, True), (4096, 1024, False), (4096, 256, True),
             (2, 1024, True), (4096, 2048, True)]
    with patch.object(ReductionHeuristic, "_persistent_xblock_vals", lambda self: list(candidates)):
        for x, r, tune in cases:
            configs = heuristic.get_persistent_configs(
                size_hints={"x": x, "r0_": r}, reduction_hint=ReductionHint.INNER,
                inductor_meta={"max_autotune": tune}, triton_meta={"device": device})
            selected = [dict(kwargs=dict(c.kwargs), num_warps=c.num_warps) for c in configs]
            xs = [c.kwargs["XBLOCK"] for c in configs]
            assert all(v == 1 or (v * r <= 4096 and v <= x) for v in xs)
            if x == 4096 and r == 1024:
                assert xs == ([1, 2, 4] if policy is not None and tune else [1])
            row = {"size_hints": {"x": x, "r0_": r}, "max_autotune": tune,
                   "proposed_xblocks": list(candidates), "configs": selected}
            result.append(row)
            print(f"x={x}, r={r}, tune={tune}: {selected}")
    return result, candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["aot", "configs"])
    parser.add_argument("--policy", choices=["baseline", "student", "reference"], default="student")
    parser.add_argument("--gpu", action="store_true", help="compile and time the candidate policy on CUDA")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.gpu and args.task != "configs":
        parser.error("--gpu belongs to the configs exercise")
    out = args.out or ROOT / "runs" / f"practice-{args.task}-{args.policy}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    out.mkdir(parents=True, exist_ok=True)
    policy = None if args.policy == "baseline" else load_policy(args.policy)
    report = {"torch": torch.__version__, "commit": torch.version.git_version,
              "policy": args.policy, "task": args.task}
    if args.task == "aot":
        report["cases"] = [aot_case(out / f"n{n}", n, policy) for n in [4, 63, 64]]
    else:
        report["cases"], candidates = config_cases(policy)
        report["device_description"] = "Recorded CUDA metadata; configuration generation runs on CPU"
        if args.gpu:
            if not torch.cuda.is_available():
                raise SystemExit("CUDA is required for --gpu; configuration checks already ran on CPU")
            from torch._inductor.heuristics.triton_codegen.reduction import ReductionHeuristic
            import codegen
            # codegen supplies isolated caches and the original numerical/timing checks.
            gpu_out = out / "gpu"
            gpu_out.mkdir()
            with patch.object(ReductionHeuristic, "_persistent_xblock_vals", lambda self: list(candidates)):
                codegen.reduction(gpu_out, rows=4096, cols=1000, looped=False, autotune=True)
            report["gpu_report"] = "gpu/report.json"
    save_json(out / "report.json", report)
    print("Results:", out)


if __name__ == "__main__":
    main()
