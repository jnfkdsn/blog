"""Extract per-call CUDA API / execution associations from one nsys 2026.1.3 export."""
import json
from pathlib import Path
import sqlite3
import sys


def collect(db, tags):
    # One host thread in the marked regions, one profiled process and GPU.
    scopes = [(s, a, b, t) for s, a, b, t in db.execute(
        "select text,start,end,globalTid from NVTX_EVENTS order by start") if s in tags]
    assert len(scopes) == len(tags) and {s[0] for s in scopes} == set(tags)
    assert len({s[3] for s in scopes}) == 1
    names = dict(db.execute("select id,value from StringIds"))
    results = {}
    for tag, a, b, tid in scopes:
        calls = db.execute("""select correlationId,nameId from CUPTI_ACTIVITY_KIND_RUNTIME
            where globalTid=? and start>=? and end<=? order by start""", (tid, a, b)).fetchall()
        assert len(set(x[0] for x in calls)) == len(calls)
        entries = []
        for cid, name in calls:
            kernel = [names[k] for k, in db.execute(
                "select shortName from CUPTI_ACTIVITY_KIND_KERNEL where correlationId=?", (cid,))]
            copies = list(db.execute(
                "select copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY where correlationId=?", (cid,)))
            if kernel or copies or "Synchronize" in names[name]:
                entries.append(dict(id=cid, api=names[name], kernels=kernel, copies=copies))
        results[tag] = entries
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    warm = json.loads((root/"warm.json").read_text())["data"]["records"]
    with sqlite3.connect((root/"sync.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        data = collect(db, warm)
    for tag, entries in data.items():
        print(tag, "FX", warm[tag]["run"], "kernels", sum(len(e["kernels"]) for e in entries),
              "copies", [c for e in entries for c in e["copies"]],
              "sync", [e["api"] for e in entries if "Synchronize" in e["api"]])
    with (root/"transfers.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
