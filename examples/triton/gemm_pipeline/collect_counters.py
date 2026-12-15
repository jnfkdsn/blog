"""Sequential GEMM profiling; keeps raw CSV and metrics separate from timing."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from device_study import NAMES, SHAPE

HERE = Path(__file__).resolve().parent
METRICS = {
    "local_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "local_store_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible_warps_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
    "issue_active_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "tensor_active_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "long_scoreboard_pct": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "short_scoreboard_pct": "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "barrier_pct": "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "wait_pct": "smsp__warp_issue_stalled_wait_per_warp_active.pct",
}


def read_metrics(path):
    lines = [line for line in path.read_text().splitlines() if line.startswith('"')]
    rows = [r for r in csv.DictReader(lines) if r.get("ID", "").isdigit()]
    assert len(rows) == 1, f"Expected one launch: {path}"
    return {key: float(rows[0][metric].replace(",", "")) for key, metric in METRICS.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=HERE.parent / "runs/gemm-device")
    ap.add_argument("--ncu", default="/usr/local/cuda/bin/ncu")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--variants", nargs="+", choices=NAMES, default=NAMES)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.rounds < 1:
        ap.error("rounds must be positive")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    rows, commands = [], []
    for trial in range(args.rounds):
        for name in (args.variants if trial % 2 == 0 else list(reversed(args.variants))):
            path = dest / f"ncu-{name}-r{trial}.csv"
            cmd = [args.ncu, "--replay-mode", "application", "--cache-control", "none",
                   "--clock-control", "none", "--profile-from-start", "off",
                   "--launch-skip", "10", "--launch-count", "1", "--csv", "--page", "raw",
                   "--print-units", "base", "--metrics", ",".join(METRICS.values()),
                   "--log-file", str(path), sys.executable, str(HERE / "device_study.py"),
                   "--mode", "profile", "--variant", name, "--output", str(dest)]
            commands.append(cmd)
            if not args.summarize_only:
                proc = subprocess.run(cmd, text=True, capture_output=True)
                path.with_suffix(".log").write_text(proc.stdout + proc.stderr)
                if proc.returncode:
                    raise RuntimeError(f"Inspect {path} and its .log: ncu returned {proc.returncode}")
            row = {"variant": name, "trial": trial, **read_metrics(path)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    report = {"shape": SHAPE, "metrics": METRICS, "commands": commands,
              "policy": {"replay": "application", "cache_control": "none", "clock_control": "none",
                         "warmup_launches": 10, "profiled_launches": 1},
              "tool": subprocess.check_output([args.ncu, "--version"], text=True), "rows": rows}
    (dest / "counters.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
