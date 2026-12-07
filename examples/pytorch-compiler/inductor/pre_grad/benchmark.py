"""Compile before/after graphs with the same backend settings and time both.

Examples (from the blog root, GPU environment):
  python examples/pytorch-compiler/inductor/pre_grad/benchmark.py batch_small batch_large
  python examples/pytorch-compiler/inductor/pre_grad/benchmark.py conv_small conv_large split
"""
import argparse
import copy
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from statistics import median

import torch
from torch.utils._pytree import tree_flatten

from models import ConvBN, LinearBranches, SplitRoundtrip
from observe import prepare, transform, target_counts

ROOT = Path(__file__).resolve().parent
TRACE_FILES = ("fx_graph_readable.py", "fx_graph_transformed.py",
               "ir_pre_fusion.txt", "ir_post_fusion.txt", "output_code.py")


def make_case(name):
    if name.startswith("batch"):
        m, k, n = (4, 64, 64) if name == "batch_small" else (256, 256, 256)
        model = LinearBranches((n, n, n), k=k).eval().cuda()
        inputs = ([torch.randn(m, k, device="cuda") for _ in range(3)],)
        return model, inputs, "batch"
    if name.startswith("conv"):
        shape = (1, 8, 4, 4) if name == "conv_small" else (4, 8, 64, 64)
        return ConvBN().eval().cuda(), (torch.randn(*shape, device="cuda"),), "conv"
    return SplitRoundtrip().cuda(), (torch.randn(262144, 12, device="cuda"),), "split"


def time_cuda_call(fn, inputs, warmup=20, repeat=100):
    for _ in range(warmup):
        fn(*inputs)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeat):
        fn(*inputs)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeat


def compile_variant(gm, inputs, folder):
    # The rule emits an internal helper after Dynamo normally finishes. This
    # experiment re-enters Dynamo to compile a selected FX rewrite, so explicitly
    # trace that helper. The upstream source and its implementation stay intact.
    for node in gm.graph.nodes:
        if (node.op == "call_function" and
                getattr(node.target, "__name__", "") == "efficient_conv_bn_eval"):
            node.target = torch._dynamo.dont_skip_tracing(node.target)
    gm.recompile()
    trace = folder / "trace"
    trace.mkdir(parents=True)
    compiled = torch.compile(gm, fullgraph=True, options={
        "pre_grad_fusion_options": {}, "efficient_conv_bn_eval_fx_passes": False,
        "freezing": False, "compile_threads": 1, "fx_graph_cache": False,
        "triton.cudagraphs": False, "trace.enabled": True,
        "trace.debug_dir": str(trace.resolve()),
    })
    result = compiled(*inputs)
    torch.testing.assert_close(result, gm(*inputs), atol=2e-5, rtol=2e-4)
    code_files = list(trace.rglob("output_code.py"))
    if len(code_files) != 1:
        raise RuntimeError(f"Expected one graph for {folder}, found {code_files}")
    hashes = {}
    for filename in TRACE_FILES:
        data = (code_files[0].parent / filename).read_bytes()
        (folder / filename).write_bytes(data)
        hashes[filename] = hashlib.sha256(data).hexdigest()
    return compiled, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()
    valid = {"batch_small", "batch_large", "conv_small", "conv_large", "split"}
    selected = args.cases or ["batch_small", "batch_large", "conv_small", "conv_large", "split"]
    if set(selected) - valid or args.rounds < 2 or args.repeat < 1:
        parser.error(f"Use cases {sorted(valid)}, rounds >= 2 and repeat >= 1")
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the configured CUDA environment with GPU access")
    out = (args.out or ROOT / "runs" / datetime.now().strftime("bench-%Y%m%d-%H%M%S-%f")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(out / ".cache")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    report = {"torch": torch.__version__, "torch_commit": torch.version.git_version,
              "device": torch.cuda.get_device_name(), "dtype": "float32", "tf32": False,
              "method": "CUDA events over repeated host calls; warm cache; alternating order",
              "warmup_calls_per_round": 20, "repeat": args.repeat, "rounds": args.rounds,
              "includes_host_submission_gaps": True, "cudagraphs": False,
              "comparison": "selected pre-grad rewrite off/on; same downstream settings",
              "cases": {}}
    with torch.no_grad():
        for name in selected:
            print(f"Compiling {name}", flush=True)
            model, inputs, kind = make_case(name)
            before = prepare(model, inputs)
            after, _ = transform(copy.deepcopy(before), kind, inputs=inputs)
            torch.testing.assert_close(before(*inputs), after(*inputs), atol=2e-5, rtol=2e-4)
            compiled, hashes = {}, {}
            for label, gm in (("before", before), ("after", after)):
                compiled[label], hashes[label] = compile_variant(gm, inputs, out / name / label)
            samples = {"before": [], "after": []}
            for round_index in range(args.rounds):
                order = ("before", "after") if round_index % 2 == 0 else ("after", "before")
                for label in order:
                    samples[label].append(time_cuda_call(compiled[label], inputs, repeat=args.repeat))
            tensors = [t for t in tree_flatten(inputs)[0] if isinstance(t, torch.Tensor)]
            report["cases"][name] = {
                "input_shapes": [list(t.shape) for t in tensors],
                "parameter_shapes": [list(t.shape) for t in model.parameters()],
                "fx_before": target_counts(before), "fx_after": target_counts(after),
                "samples_ms": samples, "median_ms": {k: median(v) for k, v in samples.items()},
                "numerics": "passed: before vs after, and each compiled vs FX",
                "artifacts_sha256": hashes,
            }
            print(name, report["cases"][name]["median_ms"], flush=True)
            (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report: {out / 'report.json'}")


if __name__ == "__main__":
    main()
