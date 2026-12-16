"""U1 observation: for every case record what Inductor built and how fast it runs.

    python fusion/observe.py            # all cases
    python fusion/observe.py chain reuse3

For each case the script writes the Inductor debug directory
(``ir_pre_fusion.txt``, ``ir_post_fusion.txt``, ``output_code.py``) under
``fusion/runs/<run>/<case>/``, captures ``WhyNoFuse`` debug reasons,
and records:

* top-level scheduler nodes before / after fusion,
* generated Triton kernels and library calls,
* CUDA kernels actually launched by eager and by the compiled function,
* median time and achieved bandwidth (compulsory bytes / time).
"""
from contextlib import contextmanager
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import bench_ms, compile_and_dump, cuda_kernels, gbps, gpu_info, new_run, save_json  # noqa: E402

import torch  # noqa: E402
from cases import CASES  # noqa: E402

@contextmanager
def capture_fusion_reasons():
    logger = torch._logging.getArtifactLogger("torch._inductor.scheduler", "fusion")
    old_level = logger.level
    reasons: list[str] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            msg = record.getMessage()
            if msg.startswith("cannot fuse ") and msg not in reasons:
                reasons.append(msg)

    handler = _Collector(level=logging.DEBUG)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        yield reasons
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def run_case(name: str, out: Path) -> dict:
    fn, make, min_bytes, options = CASES[name]
    torch.manual_seed(0)
    args = make()
    with capture_fusion_reasons() as why_no_fuse:
        compiled, dump = compile_and_dump(fn, args, out / name, options=options)
    # Same grad mode as compilation and timing: no guard failure, no recompile.
    ref, got = fn(*args), compiled(*args)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

    eager_k = cuda_kernels(fn, *args)
    comp_k = cuda_kernels(compiled, *args)
    eager_ms, comp_ms = bench_ms(fn, *args), bench_ms(compiled, *args)
    for key in ("dir", "output_code"):
        if key in dump:
            dump[key] = str(Path(dump[key]).relative_to(out))
    row = {"case": name, "options": options or {}, **dump,
           "inputs": [{"shape": list(x.shape), "dtype": str(x.dtype)} for x in args],
           "why_no_fuse": why_no_fuse,
           "eager_kernels": eager_k, "compiled_kernels": comp_k,
           "eager_ms": eager_ms, "compiled_ms": comp_ms}
    if min_bytes:
        b = min_bytes(args, ref)
        row.update(min_MB=b / 1e6, eager_GBps=gbps(b, eager_ms), compiled_GBps=gbps(b, comp_ms))
    return row


def show(r: dict) -> None:
    print(f"\n=== {r['case']}" + (f"  options={r['options']}" if r["options"] else ""))
    print(f"  pre-fusion : {r['pre_fusion']}")
    print(f"  post-fusion: {r['post_fusion']}")
    if r["why_no_fuse"]:
        print(f"  why_no_fuse: {r['why_no_fuse'][:4]}")
    print(f"  triton kernels: {r.get('triton_kernels')}  extern: {r.get('extern_calls')}")
    print(f"  launched  eager={len(r['eager_kernels'])}  compiled={len(r['compiled_kernels'])}")
    line = f"  time  eager={r['eager_ms']:.3f} ms  compiled={r['compiled_ms']:.3f} ms"
    if "min_MB" in r:
        line += (f"  | task bytes {r['min_MB']:.0f} MB -> effective eager {r['eager_GBps']:.0f} GB/s, "
                 f"compiled {r['compiled_GBps']:.0f} GB/s")
    print(line)


def main(names):
    unknown = set(names) - CASES.keys()
    if unknown:
        raise SystemExit(f"Unknown cases: {sorted(unknown)}; choose from {list(CASES)}")
    out = new_run("fusion", "observe")
    rows = []
    for name in names or CASES:
        r = run_case(name, out)
        show(r)
        rows.append(r)
    save_json(out / "report.json", {
        "device": gpu_info(), "cases": rows,
        "bandwidth_basis": "Task input/output bytes / median time; not measured DRAM throughput.",
    })
    print(f"Report: {out / 'report.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])
