"""Compare decisions across fresh processes. Each process reruns the whole study."""
import argparse
import json
from pathlib import Path
from statistics import median
from subprocess import run
import sys
from tempfile import TemporaryDirectory

from study import ALL, ROOT, GRAPHS, STRATEGIES, analyze, best, validate


def create(path):
    samples = []
    for _ in range(5):
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"study.json"
            run([sys.executable,ROOT/"study.py","--measure",file],check=True,capture_output=True)
            samples.append(json.loads(file.read_text()))
    with path.open("x") as f:
        json.dump(samples,f,indent=2)
        f.write("\n")
    return samples


def summary(samples, initial=None):
    if len(samples)!=5:
        raise ValueError("expected the five follow-up processes")
    records = []
    for index,db in enumerate(samples,1):
        if set(db)!=set(GRAPHS):
            raise ValueError("wrong graphs")
        diffs = []
        winners = []
        for g in GRAPHS:
            values = analyze(g,db[g])
            q = [best(db[g]["pilot"],s) for _,s in STRATEGIES.values()]
            winners.append("/".join(q))
            diffs.append(values["fixed"][0]-values["varied"][0])
        records.append((index,*winners,sum(diffs[1:])/1e6))
    print("run start row column (fixed/varied) held-out setup fixed-varied ms")
    for record in records:
        print(*record)
    if initial is None:
        return
    if set(initial)!=set(GRAPHS):
        raise ValueError("wrong initial graphs")
    print("six builds: fastest in U, fixed row layout loss (us/call)")
    fixed, _ = STRATEGIES["fixed"]
    for g in GRAPHS:
        validate(g, initial[g])
        losses = []
        for db in [initial, *samples]:
            block = db[g]
            times = {c:median(row[c] for row in block["audit"]) for c in ALL}
            u, r = best(times, ALL), best(times, fixed)
            gap = (times[r]-times[u]) / (1000*block["calls"])
            losses.append(f"{u}:{gap:.4f}")
        print("layout", g, *losses)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--measure",type=Path,help="new destination, needs cc")
    group.add_argument("--read",type=Path,default=ROOT/"results/restarts.json")
    cli.add_argument("--initial", type=Path, help="include a matching first study.json in the layout comparison")
    opt = cli.parse_args()
    summary(create(opt.measure) if opt.measure else json.loads(opt.read.read_text()),
            json.loads(opt.initial.read_text()) if opt.initial else None)
