"""Calibrate sustained rates and isolate profiled attention ranges. No model weights."""
import argparse
import csv
from pathlib import Path
import subprocess as sp
import sys

METRICS = ['sm__ctas_launched.sum','sm__inst_executed_pipe_tensor.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
           'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum',
           'lts__t_sectors_op_read.sum','lts__t_sectors_op_write.sum',
           'dram__bytes_read.sum','dram__bytes_write.sum']
LENGTHS = [3073,6145,12289]


def counts(folder, read, ring):
    folder.mkdir(parents=True,exist_ok=True)
    runs = {}
    for n in ([1,2,28] if ring else LENGTHS):
        for mode in (["native","trial"] if ring else ["auto","six"]):
            target = [Path(__file__).with_name("addresses.py"),mode,str(n)] if ring else [__file__,"--profile",str(n),mode]
            name = folder/f"{n}-{mode}"
            report = name.with_suffix(".ncu-rep")
            if not read:
                sp.run(["ncu","--replay-mode","app-range","--cache-control","none",
                        "--clock-control","none","--metrics",",".join(METRICS),"--export",name,
                        sys.executable,*target],check=True)
            text = sp.check_output(["ncu","-i",report,"--print-units","base","--csv"],text=True)
            name.with_suffix(".csv").write_text(text)
            rows = [r for r in csv.DictReader(text.splitlines()) if r.get("Metric Name") in METRICS]
            assert len(rows)==len(METRICS)
            runs[name.name] = {r["Metric Name"]:int(r["Metric Value"].replace(",","")) for r in rows}
    from fixture import save
    save("banks" if ring else "traffic",calls=28 if ring else 8,counts=runs)


def make(s,mode):
    from fixture import Plan, options
    width = "auto" if mode=="auto" else (max(s.pages)+5)//6
    return Plan(s,range(6),options(width))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts",type=Path)
    ap.add_argument("--ring",action="store_true")
    ap.add_argument("--read",action="store_true")
    ap.add_argument("--profile",nargs=2)
    a = ap.parse_args()
    if a.counts:
        counts(a.counts,a.read,a.ring)
        return
    from fixture import torch, Scene, preflight, sample, graph, launches, save
    preflight(1800)
    with torch.inference_mode():
        if a.profile:
            n,mode = a.profile
            p = make(Scene([int(n)]+[33]*5),mode)
            for _ in range(32):
                p.fast()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            for _ in range(8):
                p.fast()
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            return
        cases = {}
        a,b = [torch.randn(2048,2048,device="cuda",dtype=torch.bfloat16) for _ in range(2)]
        c = torch.empty_like(a)
        cases["bf16"] = graph(lambda:torch.mm(a,b,out=c),calls=4)
        # The graphs retain addresses only. Keep each copy buffer alive.
        arrays = [(torch.randn(m<<18,device="cuda"),torch.empty(m<<18,device="cuda"))
                  for m in [4,16,128]]
        for m,(x,y) in zip([4,16,128],arrays):
            cases[f"copy{m}"] = graph(lambda:y.copy_(x),calls=4)
        rates = sample(cases,calls=4,rounds=17)
        del cases,arrays
        rows = {}
        for n in LENGTHS:
            scene = Scene([n]+[33]*5)
            ps = {k:make(scene,k) for k in ("auto","six")}
            t = sample({k:graph(p.fast) for k,p in ps.items()},rounds=21)
            rows[n] = dict(us=t, launch={k:launches(p.fast) for k,p in ps.items()})
        save("rates",calibration=rates, rows=rows)


if __name__=="__main__":
    main()
