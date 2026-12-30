"""Compare decisions across fresh processes. Each process reruns the whole study."""
import argparse
import json
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

from study import ROOT, GRAPHS, STRATEGIES, analyze, best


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


def summary(samples):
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


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--measure",type=Path,help="new destination, needs cc")
    group.add_argument("--read",type=Path,default=ROOT/"results/restarts.json")
    opt = cli.parse_args()
    summary(create(opt.measure) if opt.measure else json.loads(opt.read.read_text()))
