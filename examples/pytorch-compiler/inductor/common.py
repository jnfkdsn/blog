"""Shared helpers for the Inductor optimization units.

Import this module before importing torch in an experiment script: it fixes
cache and output locations so that every run leaves comparable evidence under
the unit's local ``runs/`` directory.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"

# Observation runs must really compile; cached graphs would skip IR dumps.
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(CACHE / "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(CACHE / "triton"))
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")

import torch  # noqa: E402
import triton  # noqa: E402
from torch._inductor import config  # noqa: E402

DEVICE = "cuda"


def new_run(unit: str, label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = ROOT / unit / "runs" / f"{stamp}-{os.getpid()}-{label}"
    path.mkdir(parents=True)
    return path


# ---------------------------------------------------------------- environment
def gpu_info() -> dict:
    p = torch.cuda.get_device_properties(0)
    return {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "triton": triton.__version__,
        "device": p.name,
        "capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "l2_bytes": getattr(p, "L2_cache_size", None),
        "memory_bytes": p.total_memory,
    }


# ------------------------------------------------------------------- timing
def bench_ms(fn, *args, flush_l2: bool = True, rep: int = 200) -> float:
    """Median runtime in milliseconds.

    ``triton.testing.do_bench`` zeroes a 256 MB buffer before every repetition,
    so inputs smaller than L2 are not served from a warm cache. ``flush_l2``
    False uses plain CUDA events in a tight loop, which is useful only to
    demonstrate how a warm L2 inflates apparent bandwidth.
    """
    if flush_l2:
        return float(triton.testing.do_bench(lambda: fn(*args), warmup=50, rep=rep,
                                             return_mode="median"))
    for _ in range(20):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(100):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*args)
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2]


def nbytes(*tensors) -> int:
    total = 0
    for t in tensors:
        if isinstance(t, (tuple, list)):
            total += nbytes(*t)
        elif isinstance(t, torch.Tensor):
            total += t.numel() * t.element_size()
    return total


def gbps(num_bytes: int, ms: float) -> float:
    return num_bytes / (ms * 1e-3) / 1e9


# ------------------------------------------------------------ kernel counting
def cuda_kernels(fn, *args) -> list[str]:
    """Names of the device kernels launched by one call (after warm-up)."""
    from torch.profiler import ProfilerActivity, profile

    fn(*args)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(*args)
        torch.cuda.synchronize()
    names = []
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA:
            if ev.name.startswith(("Memcpy", "Memset")):
                continue
            names.append(ev.name)
    return names


# --------------------------------------------------------- inductor artifacts
def compile_and_dump(fn, args, out_dir: Path, options: dict | None = None):
    """Compile ``fn`` with IR tracing enabled and return (compiled_fn, summary).

    Two rules keep the dumped IR identical to the code that is later timed:

    * Compile in the same grad mode as the later calls. Dynamo guards on global
      state such as ``grad_mode``; compiling under ``no_grad`` and timing in grad
      mode triggers a recompilation.
    * Pass Inductor overrides via ``options``. A recompilation reads the config
      active at that moment, so overrides that were only set by a temporary
      ``config.patch`` are lost; ``options`` stays bound to the compiled backend.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch._dynamo.reset()
    with config.patch({"trace.enabled": True, "trace.debug_dir": str(out_dir)}):
        compiled = torch.compile(fn, fullgraph=True, options=options)
        compiled(*args)
        torch.cuda.synchronize()
    return compiled, summarize_dump(out_dir)


_OP_LINE = re.compile(r"^(op[\w]*): (\w+)")
_SNODE_HEADER = re.compile(r"\.snodes\[\d+\]\s*=\s*$")


def _latest(out_dir: Path, name: str) -> Path | None:
    files = sorted(out_dir.rglob(name), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def summarize_dump(out_dir: Path) -> dict:
    pre, post, code = (_latest(out_dir, n) for n in
                       ("ir_pre_fusion.txt", "ir_post_fusion.txt", "output_code.py"))
    summary: dict = {"dir": str(pre.parent if pre else out_dir)}
    for key, path in (("pre_fusion", pre), ("post_fusion", post)):
        nodes = []
        if path:
            prev = ""
            for line in path.read_text().splitlines():
                m = _OP_LINE.match(line)
                if m and not _SNODE_HEADER.search(prev):
                    nodes.append(f"{m.group(1)}: {m.group(2)}")
                prev = line
        summary[key] = nodes
    if code:
        text = code.read_text()
        summary["triton_kernels"] = re.findall(r"^def (triton_\w+)\(", text, re.M)
        summary["extern_calls"] = sorted(set(re.findall(r"extern_kernels\.(\w+)\(", text)))
        summary["output_code"] = str(code)
    return summary


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
