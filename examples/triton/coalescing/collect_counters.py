"""Collect a small set of memory counters, sequentially, apart from timing."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
METRICS = [
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "lts__t_sectors_srcunit_tex_op_read.sum",
    "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
    "dram__bytes_read.sum",
]
KEYS = ["load_requests", "load_sectors", "store_requests", "store_sectors",
        "l2_read_sectors", "l2_read_miss_sectors", "dram_read_bytes"]


def read_metrics(path):
    lines = [s for s in path.read_text().splitlines() if s.startswith('"')]
    rows = [r for r in csv.DictReader(lines) if r.get("ID", "").isdigit()]
    assert len(rows) == 1, f"Expected one profiled launch in {path}: {len(rows)}"
    return {key: int(float(rows[0][metric].replace(",", "")))
            for key, metric in zip(KEYS, METRICS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=HERE.parent / "runs/coalescing-device")
    ap.add_argument("--ncu", default="/usr/local/cuda/bin/ncu")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--sizes-mib", nargs="+", type=int, default=[2, 128])
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.rounds < 1 or min(args.sizes_mib) < 1:
        ap.error("Use positive rounds and sizes.")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    rows, commands = [], []
    for trial in range(args.rounds):
        for size in args.sizes_mib:
            for name in ("initial", "coalesced", "weak_alignment"):
                path = dest / f"ncu-{name}-{size}-r{trial}.csv"
                cmd = [args.ncu, "--replay-mode", "application", "--cache-control", "none",
                       "--clock-control", "none", "--profile-from-start", "off",
                       "--launch-skip", "10", "--launch-count", "1",
                       "--csv", "--page", "raw", "--print-units", "base",
                       "--metrics", ",".join(METRICS), "--log-file", str(path),
                       sys.executable, str(HERE / "measure.py"), "--mode", "profile",
                       "--variant", name, "--sizes-mib", str(size), "--output", str(dest)]
                commands.append(cmd)
                if not args.summarize_only:
                    proc = subprocess.run(cmd, text=True, capture_output=True)
                    path.with_suffix(".log").write_text(proc.stdout + proc.stderr)
                    if proc.returncode:
                        raise RuntimeError(f"Profiling failed; inspect {path} and {path.with_suffix('.log')}")
                row = {"variant": name, "input_mib": size, "trial": trial,
                       "tiles": size * 256, **read_metrics(path)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    report = {"tool": subprocess.check_output([args.ncu, "--version"], text=True),
              "policy": {"replay": "application", "cache_control": "none",
                         "clock_control": "none", "warmup_launches": 10,
                         "profiled_launches": 1, "valid_cols": 32},
              "metrics": dict(zip(KEYS, METRICS)), "commands": commands, "rows": rows}
    (dest / "counters.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
