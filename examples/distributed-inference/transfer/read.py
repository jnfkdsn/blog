"""Standard library. Check trace ordering and geometry, not the original logits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"


def history(path):
    data = json.loads(path.read_text())
    ref = data["expected"]
    assert ref == [576,3538,702,264] and data["first"] == ref[0]
    prompt = data["prompt"]
    assert prompt == json.loads((HERE.parents[1]/"context/results/qwen.json").read_text())["prompt"]
    assert set(data["cases"]) == {"bulk","prefix","expired","int8","window","swap"}
    for mode, obj in data["cases"].items():
        n = {"prefix":16, "expired":0}.get(mode,27)
        expected = ref if n<27 else ref[1:]
        payload = n*28*2*8*(132 if mode=="int8" else 512)
        assert obj["cached"] == n and obj["payload"] == payload
        assert obj["first_input"] == (prompt[n:] if n<27 else ref[:1])
        assert obj["mismatch"] == ([0,1] if mode=="swap" else [])
        assert obj["slots_bytes"] == (payload//2 if mode=="window" else payload)
        tv = obj["tv"]
        assert len(tv) == len(expected) == len(obj["top"])
        assert all(math.isfinite(v) and 0<=v<=1 for v in tv)
        if mode == "swap":
            assert tv[0] > .1
        elif mode != "int8":
            assert obj["top"] == expected and max(tv)<1e-4
        if n:
            slots, groups = (2,4) if mode=="window" else (1,1)
            desired = []
            for i in range(slots):
                desired.append(["post",i,i])
            if groups>slots:
                desired.append(["no_slot",slots])
            for i in range(groups):
                desired.extend([["done",i,i%slots],["copied",i,i%slots]])
                if i+slots < groups:
                    desired.append(["post",i+slots,i%slots])
                desired.append(["enter",i,i*(28//groups)])
            desired.append(["released"])
            trace = obj["trace"]
            assert all(r[-1] in {"PROC","DONE"} for r in trace if r[0]=="post")
            assert [r[:-1] if r[0]=="post" else r for r in trace] == desired
        else:
            assert obj["trace"] == [["stale",4]]
        print(mode, payload, "bytes", obj["top"], "TV", [f"{v:.6g}" for v in tv])


def vision(path):
    data = json.loads(path.read_text())
    assert data["grid"] == [[1,8,12]]*2 and data["width"]*12*2 == data["packet_bytes"] == 24576
    assert data["order"] == [[1,0],[0,12],[1,12],[0,0]]
    plane = bytes([255]) * (128*192)
    blank = bytes(2*len(plane))
    assert data["hashes"] == [hashlib.sha256(x).hexdigest()
                               for x in (plane+blank, blank+plane)]
    assert [r["question"] for r in data["cases"]] == ["一","二","描述"]
    for r in data["cases"]:
        n = len(r["ids"])
        assert r["slots"] == [i for i, token in enumerate(r["ids"]) if token == 248056]
        assert r["slots"] == list(range(4,28)) + list(range(30,54))
        for label,w in [("coords",6),("alt",4)]:
            def position(t):
                for off, base in ((4,4),(30,12)):
                    if off <= t < off+24:
                        row, col = divmod(t-off, w)
                        return base, base+row, base+col
                return (t-18*(t>=28)-18*(t>=54),)*3
            assert list(zip(*r[label], strict=True)) == [position(i) for i in range(n)]
        assert r["delta"] == -36
        assert r["restore"] == r["native"] and r["restore"]["tv"] == 0
        assert len(r["next"]) == 3
        for item in [r["swapped"],r["grid_only"],*r["next"]]:
            assert 0 <= item["tv"] <= 1 and item["top"] >= 0
        print(r["question"], r["native"]["token"], "swap", r["swapped"]["token"],
              "grid TV", r["grid_only"]["tv"], "next at", n-36, "vs", n,
              "TV", [v["tv"] for v in r["next"][1:]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kv", type=Path, default=HERE/"handoff.json")
    p.add_argument("--media", type=Path, default=HERE/"media.json")
    args = p.parse_args()
    history(args.kv)
    vision(args.media)
