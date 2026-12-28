"""Keep named CPU scopes, runtime IDs and GPU intervals. Tested on nsys 2026.1.3."""
import json
from pathlib import Path
import sqlite3
import sys


def extract(db):
    names = {"service", "switch", "turn1", "turn2", "prepare", "forward", "sample",
             "return", "receive", "plan", "embedding", "rotary", "snapshot",
             "vocab", "L0.Q", "L0.write", "L0.read"}
    marks = [(key, a, b, tid) for key, a, b, tid in db.execute(
        "select text,start,end,globalTid from NVTX_EVENTS order by start") if key in names]
    (_, origin, end, thread), = [row for row in marks if row[0] == "service"]
    assert all(row[3] == thread and origin <= row[1] < row[2] <= end for row in marks)
    # Single host thread, single traced PID and CUDA context. Reject collisions.
    intervals = [(key, a-origin, b-origin) for key, a, b, _ in marks]
    fields = "id api scope enter leave".split()
    api = {}
    for cid, name, a, b in db.execute("""
            select correlationId, value, start, end from CUPTI_ACTIVITY_KIND_RUNTIME
            join StringIds on nameId=id where globalTid=? and start>=? and end<=?
            order by start""", (thread, origin, end)):
        owner = [key for key, x, y in intervals if x <= a-origin and b-origin <= y]
        assert cid not in api and owner
        api[cid] = [cid, name, "/".join(owner[1:]), a-origin, b-origin]

    context = set()
    def activity(table, extra):
        for row in db.execute("select correlationId, globalPid, deviceId, contextId, streamId, "
                              +extra+" from CUPTI_ACTIVITY_KIND_"+table):
            cid, pid, dev, ctx, stream, *data = row
            context.add((pid, dev, ctx))
            if table == "SYNCHRONIZATION" and not data[-1]:
                # Ignore global and stream synchronizations without an event ID,
                # including a device barrier following the end of 'service'.
                continue
            if cid not in api:
                raise ValueError(("activity outside named interval", cid))
            yield cid, stream, *data

    strings = dict(db.execute("select id,value from StringIds"))
    ops = []
    for name, extra in [("KERNEL", "shortName"), ("MEMCPY", "bytes,copyKind"), ("MEMSET", "bytes")]:
        for cid, stream, a, b, *attrs in activity(name, "start,end,"+extra):
            if name == "KERNEL":
                attrs[0] = strings[attrs[0]]
            ops.append([cid, name, stream, a-origin, b-origin, *attrs])
    events = {}
    for table in ["CUDA_EVENT", "SYNCHRONIZATION"]:
        for cid, stream, event, sync in activity(table, "eventId,eventSyncId"):
            if sync:
                events[str(cid)] = dict(stream=None if stream == 2**32-1 else stream,
                                        event=event, sync=sync)
    if len(context) != 1:
        raise ValueError("use one process, device and context")
    return dict(unit="ns", ranges=intervals, host_fields=fields, host=list(api.values()),
                gpu_fields="id kind stream start end name_or_bytes copy_kind_if_any".split(),
                gpu=sorted(ops, key=lambda op: op[3]), events=events)


def selected(data):
    """A different recording with four extra probes. Keep only their submissions."""
    scopes = {"plan", "embedding", "rotary", "snapshot"}
    ranges = [r for r in data["ranges"] if r[0] in scopes | {"service", "turn1", "turn2"}]
    for scope in scopes:
        if sum(r[0] == scope for r in ranges) != 2:
            raise ValueError("use the recording from --inspect")
    host = [r for r in data["host"] if r[2].split("/")[-1] in scopes]
    ids = {r[0] for r in host}
    return dict(data, selection=sorted(scopes), ranges=ranges, host=host,
                gpu=[r for r in data["gpu"] if r[0] in ids],
                events={k: v for k, v in data["events"].items() if int(k) in ids})


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["--focus"]):
        raise SystemExit("extract.py INPUT.sqlite OUTPUT.json [--focus]")
    with sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+"?mode=ro", uri=True) as db:
        data = extract(db)
    if sys.argv[3:]:
        data = selected(data)
    with Path(sys.argv[2]).open("x") as f:
        f.write("{\n")
        for i, (name, value) in enumerate(data.items()):
            if i:
                f.write(",\n")
            f.write(json.dumps(name)+": ")
            if name in ("host", "gpu", "ranges"):
                f.write("[\n"+",\n".join(json.dumps(row) for row in value)+"\n]")
            else:
                f.write(json.dumps(value))
        f.write("\n}\n")
