"""Wall time of a fresh optimizer process (including the time wrapper), Linux."""
import json
import subprocess
import time
import paths

OUT = paths.HERE / "runs" / "cost"
ROUNDS = 12
JOBS = [(n, e, m) for n in (128, 2048) for e in (1, n // 4)
        for m in ("high", "early", "stock")]


def source(n, e):
    return "".join(paths.case(f"f{i}", 100 if i < e else 99, 100) for i in range(n))


def command(mode):
    if mode == "stock":
        args = [paths.MLIR, "--int-range-optimizations"]
    else:
        args = [paths.BUILD / "course-opt", "--course-min=facts", "--course-solve",
                "--course-replace"]
    return args + ["--mlir-disable-threading", "--verify-each"]


def checked(mode, text):
    path = OUT / "input.mlir"
    path.write_text(text)
    output = subprocess.run([*command(mode), path], capture_output=True, text=True, check=True)
    return paths.returned(output.stdout)


def prepare_inputs():
    for n in (128, 2048):
        for mode in ("high", "early", "stock"):
            for e in (0, 1, n // 4):
                full = source(n, e)
                part = source(e, e)
                if mode != "high":
                    full, _ = paths.run(full, "--my-expand")
                    if part:
                        part, _ = paths.run(part, "--my-expand")
                result = checked(mode, full)
                assert result == {f"f{i}": int(i >= e) for i in range(n)}
                if e == 0:
                    cached = result
                    continue
                assert (cached | checked(mode, part)) == result
                for policy, ir in [("all", full), ("slice", part)]:
                    (OUT / f"{n}-{e}-{mode}-{policy}.mlir").write_text(ir)


def trial(job):
    n, e, mode, policy = job
    src = OUT / f"{n}-{e}-{mode}-{policy}.mlir"
    record = OUT / "rss.txt"
    cmd = ["/usr/bin/time", "-o", record, "-f", "%M", *command(mode), src]
    start = time.perf_counter_ns()
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    ms = (time.perf_counter_ns() - start) / 1e6
    return f"{ms:.4f} {int(record.read_text())}"


def timers():
    # An independent run. MLIR reports inclusive pass times at this granularity.
    modes = ["high", "early", "stock"]
    rows = ["round mode parser_ms pass_ms output_ms rest_ms total_ms"]
    for i in range(ROUNDS):
        for mode in modes[i % 3:] + modes[:i % 3]:
            src = OUT / f"2048-1-{mode}-all.mlir"
            cmd = [*command(mode), src, "--mlir-timing", "--mlir-timing-display=tree",
                   "--mlir-output-format=json", "-o", "/dev/null"]
            text = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
            records = json.loads(text[text.index("[\n"):])
            name = "ArithIntRangeOpts" if mode == "stock" else "{anonymous}::Solve"
            assert [r["name"] for r in records] == ["Parser", name, "Output", "Rest", "Total"]
            rows.append(f"{i} {mode} " + " ".join(f"{r['wall']['duration']*1000:.1f}" for r in records))
    (OUT / "timers.txt").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    paths.prepare()
    OUT.mkdir(exist_ok=True)
    prepare_inputs()
    jobs = [(*job, p) for job in JOBS for p in ("all", "slice")]
    rows = ["round n changed mode policy reanalyzed wall_ms peak_KiB"]
    for job in jobs:
        trial(job)
    for i in range(ROUNDS):
        # Vary the first job and alternate traversal order.
        order = jobs[i:] + jobs[:i]
        for job in order[::1 if i % 2 == 0 else -1]:
            n, e, m, p = job
            amount = n if p == "all" else e
            rows.append(f"{i} {n} {e} {m} {p} {amount} {trial(job)}")
    (OUT / "times.txt").write_text("\n".join(rows) + "\n")
    print(len(rows) - 1, "fresh processes")
    timers()
