"""GPU observations for stages 2--7. Each invocation measures one configuration.

The template_* cases explicitly bypass only the small-GPU candidate heuristic
inside this process. They demonstrate candidate/codegen mechanics, not defaults.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import bench_ms, compile_and_dump, gpu_info, new_run, save_json
import torch
from torch._dynamo.utils import counters


def attention(q, k, v):
    return ((q @ k.transpose(-2, -1)) * 0.125).softmax(-1) @ v


def attention_sigmoid(q, k, v):
    return ((q @ k.transpose(-2, -1)) * 0.125).sigmoid() @ v


def matmul(a, b):
    return a @ b


def gemm(a, b, bias):
    return ((a @ b) + bias).relu()


def view_only(x):
    return x.t()


def flatten_transpose(x):
    return x.t().reshape(-1)


def chain(x, w):
    a = x @ w
    b = a @ w
    return b @ w


def live_chain(x, w):
    a = x @ w
    b = a @ w
    return b @ w, a


def branch_sums(x, w1, w2):
    a = x @ w1
    b = x @ w2
    return a.sum(), b.sum()


CASES = ["attention", "attention_sigmoid", "pad_default", "pad_forced", "view",
         "flatten", "gemm_default", "template_fused", "template_separate",
         "reuse", "no_reuse", "live", "pool", "cudagraph", "peak_baseline", "peak_reorder"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=CASES)
    p.add_argument("--out", type=Path)
    p.add_argument("--size", type=int, default=256, help="square GEMM/chain dimension")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This experiment requires CUDA.")
    torch.manual_seed(17)
    out = args.out or new_run("stages", args.case)
    out.mkdir(parents=True, exist_ok=True)
    n = args.size
    rand = lambda *shape: torch.randn(*shape, device="cuda", dtype=torch.float16) * 0.1
    options = {"compile_threads": 1, "triton.cudagraphs": False}
    context = contextlib.nullcontext()
    memory_log = logging.getLogger("torch._inductor.memory")
    memory_log.setLevel(logging.INFO)
    memory_log.addHandler(logging.FileHandler(out / "memory.log"))
    if args.case.startswith("attention"):
        fn = attention_sigmoid if args.case.endswith("sigmoid") else attention
        inputs = tuple(torch.randn(2, 4, 32, 64, device="cuda", dtype=torch.float16)
                       for _ in range(3))
    elif args.case.startswith("pad"):
        fn, inputs = matmul, (rand(256, 255), rand(255, 256))
        options.update(shape_padding=True, force_shape_pad=args.case == "pad_forced")
    elif args.case in ("view", "flatten"):
        fn = view_only if args.case == "view" else flatten_transpose
        inputs = (torch.arange(12, device="cuda", dtype=torch.float32).reshape(3, 4),)
    elif args.case.startswith("template") or args.case == "gemm_default":
        fn, inputs = gemm, (rand(n, n), rand(n, n), rand(n))
        if args.case.startswith("template"):
            options.update(max_autotune_gemm=True, max_autotune_gemm_backends="TRITON",
                           epilogue_fusion=args.case == "template_fused",
                           benchmark_epilogue_fusion=True)
            context = patch("torch._inductor.utils.is_big_gpu", return_value=True)
    elif args.case.startswith("peak_"):
        fn, inputs = branch_sums, (rand(n, n), rand(n, n), rand(n, n))
        options.update(reorder_for_locality=False,
                       reorder_for_peak_memory=args.case == "peak_reorder")
    else:
        fn = live_chain if args.case == "live" else chain
        inputs = rand(n, n), rand(n, n)
        if args.case == "no_reuse":
            options.update(allow_buffer_reuse=False, inplace_buffers=False)
        if args.case == "pool":
            options.update(memory_planning=True, memory_pool="combined")
        if args.case == "cudagraph":
            options["triton.cudagraphs"] = True

    def before_joint(graph):
        (out / "joint_before.py").write_text(graph.python_code("self").src)

    def after_joint(graph):
        (out / "joint_after.py").write_text(graph.python_code("self").src)

    options.update(joint_custom_pre_pass=before_joint, joint_custom_post_pass=after_joint)
    counters.clear()
    with torch.no_grad(), context:
        compiled, dump = compile_and_dump(fn, inputs, out / "trace", options)
        for sample in range(3):
            fresh = tuple(t.clone().add_(0.01 * sample) for t in inputs)
            torch.compiler.cudagraph_mark_step_begin()
            expected = fn(*fresh)
            actual = compiled(*fresh)
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-2)
            del actual, expected
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            warm = compiled(*inputs)
            del warm
        torch.cuda.synchronize()
        def run():
            return compiled(*inputs)
        # Timed samples include host submission gaps; no performance claim is
        # made from one sample. The three medians are retained, not best-picked.
        samples = [bench_ms(run, rep=100) for _ in range(3)]
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.compiler.cudagraph_mark_step_begin()
        result = compiled(*inputs)
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - baseline
        from torch.profiler import profile, ProfilerActivity
        del result
        torch.compiler.cudagraph_mark_step_begin()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            result = compiled(*inputs)
            torch.cuda.synchronize()
        event_names = sorted({e.name for e in prof.events()
                              if "Launch" in e.name or "Graph" in e.name})
    trace_dir = Path(dump["dir"])
    for name in ("fx_graph_readable.py", "fx_graph_transformed.py", "ir_pre_fusion.txt",
                 "ir_post_fusion.txt", "output_code.py"):
        if (trace_dir / name).exists():
            shutil.copy2(trace_dir / name, out / name)
    info = {"environment": gpu_info(), "commit": torch.version.git_version,
            "case": args.case, "shape": [list(t.shape) for t in inputs],
            "options": {k: v for k, v in options.items() if not callable(v)},
            "candidate_gate_override": args.case.startswith("template"),
            "pre_fusion": dump["pre_fusion"], "post_fusion": dump["post_fusion"],
            "triton_kernels": dump.get("triton_kernels", []),
            "extern_calls": dump.get("extern_calls", []),
            "median_ms_samples": samples, "allocator_peak_increment_bytes": peak_delta,
            "profiler_launch_events": event_names,
            "counters": {k: dict(v) for k, v in counters.items() if v}, "value_checks": 3}
    save_json(out / "report.json", info)
    print(args.case, "pre/post nodes", len(info["pre_fusion"]), len(info["post_fusion"]))
    print("Triton", info["triton_kernels"], "external", info["extern_calls"])
    print("median samples (ms)", samples, "peak increment (bytes)", peak_delta)
    print("launch events", event_names)
    print("Results:", out)


if __name__ == "__main__":
    main()
