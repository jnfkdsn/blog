"""Collect a separate app-range report for one grouped gate/up projection."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

REPS = 8
MODES = ['even','few','split']
METRICS = ['sm__ctas_launched.sum', 'sm__inst_executed_pipe_tensor.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
           'lts__t_sectors_op_read.sum', 'dram__bytes_read.sum']


def run(key):
    from layer import torch, device, make_rows, CASES, plan, mul
    device(512)
    torch.manual_seed(570)
    x, ids = make_rows(CASES[key])
    w = torch.randn(16,512,512,device='cuda',dtype=torch.bfloat16)
    table = plan(ids.int())
    assert table[-1].item() == sum((n+15)//16*16 for n in CASES[key])
    for _ in range(5):
        y = mul(x,w,table,False,True)
    assert torch.isfinite(y).all()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for _ in range(REPS):
        y = mul(x,w,table,False,True)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def library(key):
    from importlib import import_module
    from layer import torch, device, make_rows, CASES
    fm = import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    device(512)
    torch.manual_seed(570)
    x, ids = make_rows(CASES[key])
    w1, w2 = [torch.randn(16,512,k,device='cuda',dtype=torch.bfloat16) for k in (512,256)]
    weights = x[:,:16].float().gather(1,ids).softmax(-1)
    calls = []
    fn = fm.invoke_fused_moe_kernel

    def capture(*args,**kw):
        calls.append((args,kw))
        return fn(*args,**kw)

    fm.invoke_fused_moe_kernel = capture
    try:
        y = fm.fused_experts(x,w1,w2,weights,ids.int())
    finally:
        fm.invoke_fused_moe_kernel = fn
    assert len(calls)==2 and torch.isfinite(y).all()
    args,kw = calls[0]
    for _ in range(5):
        fn(*args,**kw)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for _ in range(REPS):
        fn(*args,**kw)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    cfg = dict(up=args[12], down=calls[1][0][12], capacity=args[7].numel(),used=args[9].item())
    print("CALL_CONFIG "+json.dumps(cfg),flush=True)


def counters(folder, read, only, lib):
    folder.mkdir(parents=True, exist_ok=True)
    result, configs = {}, {}
    for case in MODES:
        name = folder / (("library-" if lib else "group-") + case)
        if not read and (not only or case == only):
            run = subprocess.run(
                [
                    "ncu",
                    "--replay-mode",
                    "app-range",
                    "--cache-control",
                    "none",
                    "--clock-control",
                    "none",
                    "--metrics",
                    ",".join(METRICS),
                    "--export",
                    name,
                    sys.executable,
                    __file__,
                    "--case",
                    case,
                ] + (["--library"] if lib else []),
                check=True, stdout=subprocess.PIPE, text=True,
            )
            if lib:
                lines = [s[12:] for s in run.stdout.splitlines() if s.startswith("CALL_CONFIG ")]
                assert lines
                name.with_suffix(".json").write_text(lines[-1])
        if lib:
            configs[case] = json.loads(name.with_suffix(".json").read_text())
        raw = subprocess.check_output(
            ["ncu", "-i", name.with_suffix(".ncu-rep"), "--print-units", "base", "--csv"]
        ).decode()
        name.with_suffix(".csv").write_text(raw)
        rows = [r for r in csv.DictReader(raw.splitlines()) if r.get("Metric Name") in METRICS]
        assert len(rows) == len(METRICS)
        values = {r["Metric Name"]: int(r["Metric Value"].replace(",", "")) for r in rows}
        assert set(values) == set(METRICS)
        result[case] = values
    report = dict(calls=REPS, counts=result)
    if lib:
        report["configs"] = configs
    (folder / ("library.json" if lib else "counters.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=MODES)
    ap.add_argument("--ncu", type=Path)
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--library", action="store_true")
    opt = ap.parse_args()
    if opt.ncu:
        counters(opt.ncu, opt.read, opt.case, opt.library)
    elif opt.case:
        (library if opt.library else run)(opt.case)
    else:
        ap.print_help()
