"""Vary the observation window for n=6145. Time the same 12-call graph outside NCU."""
import csv
import sys
import subprocess as sp
from pathlib import Path
from hardware import make,METRICS


def profile(folder):
    rows = {}
    for name in ["auto","six"]:
        f = folder/("graph-"+name)
        sp.run(["ncu","--replay-mode","app-range","--cache-control","none",
                "--clock-control","none","--metrics",",".join(METRICS),"--export",f,
                sys.executable,__file__,"--profile",name],check=True)
        text = sp.check_output(["ncu","-i",f.with_suffix(".ncu-rep"),"--print-units",
                                "base","--csv"],text=True)
        f.with_suffix(".csv").write_text(text)
        rows[name] = {r["Metric Name"]:int(r["Metric Value"].replace(",",""))
                      for r in csv.DictReader(text.splitlines()) if r.get("Metric Name") in METRICS}
        assert len(rows[name])==len(METRICS)
    from fixture import save
    save("window",calls=48,counts=rows)


def measure():
    from fixture import torch,preflight,graph,Scene,sample,save
    preflight(1100)
    with torch.inference_mode():
        s = Scene([6145]+[33]*5)
        if len(sys.argv)>1:
            p = make(s,sys.argv[2])
            g = graph(p.fast)
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            for _ in range(4):
                g.replay()
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            return
        plans = {name:make(s,name) for name in ["auto","six"]}
        graphs = {k:graph(p.fast) for k,p in plans.items()}
        save("repeat6145",us=sample(graphs,rounds=31))


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--counts":
        out = Path(sys.argv[2])
        out.mkdir(exist_ok=True,parents=True)
        profile(out)
    else:
        measure()
