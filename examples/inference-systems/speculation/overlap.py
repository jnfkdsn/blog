"""Compare the actual top-8 policies at the same input. Standard library only."""
from math import exp, fsum, isfinite
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]/"results/speculation"


def policy(row):
    assert len(row)==8 and len({i for i,_ in row})==8 and all(isfinite(x) for _,x in row)
    assert sorted(row,key=lambda t:(-t[1],t[0]))==row
    weights={i:exp(z-row[0][1]) for i,z in row}
    return {k:v/fsum(weights.values()) for k,v in weights.items()}


def main(data):
    for j,item in enumerate(data["rows"]):
        table=item["scores"]
        p=policy(table["full"])
        print("input",j,"target",next(iter(p)))
        for label in ["small","14","24"]:
            q=policy(table[label])
            overlap=fsum(min(v,p.get(k,0)) for k,v in q.items())
            print(label,"first",next(iter(q)),"common",len(p.keys()&q.keys()),
                  "overlap",round(overlap,6),"greedy draft vs sampling",round(p.get(next(iter(q)),0.),6))
    for t in data["tokenizers"]:
        if t["target"]!=t["other"]:
            print(t["text"][:14],t["target"],t["other"])


if __name__=="__main__":
    main(json.loads((Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"proposers.json").read_text()))
