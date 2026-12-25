"""Replay verifier decisions and aggregate device timings without PyTorch."""
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[1]/"results/speculation"


def audit(run,inputs,limit,stop,method,width):
    # Rediscover the longest matching prefix of each pair of ID lists.
    result=[[] for _ in inputs]
    live=list(range(len(inputs)))
    stats=Counter()
    lengths=Counter()
    for batch in run["trace"]:
        assert live and len(batch)==len(live)
        next_round=[]
        for i,item in zip(live,batch,strict=True):
            draft=item["draft"]
            rows=item["target"]
            assert len(rows)==len(draft)+1 and len(draft)<=min(width,limit-len(result[i]))
            if method=="model":
                assert len(draft)==min(width,limit-len(result[i]))
            hits=0
            for a,b in zip(draft,rows):
                if a!=b:
                    break
                hits+=1
            if method=="lookup":
                text=inputs[i]+result[i]
                # Enumerate all previous suffix occurrences. Match length first,
                # then use the closest one with at least one token after it.
                n,j=max(((n,j) for j in range(len(text))
                         for n in range(1,min(8,len(text)-j-1)+1)
                         if text[j:j+n]==text[-n:]),default=(0,0))
                k=min(width,limit-len(result[i]))
                assert draft==(text[j+n:j+n+k] if n else [])
            expected=rows[:hits+1]
            reason="bonus" if hits==len(draft) else "replace"
            emit=[]
            for y in expected:
                emit.append(y)
                if y in stop:
                    reason="eos"
                    break
                if len(result[i])+len(emit)==limit:
                    reason="limit"
                    break
            count=min(hits,len(emit))
            assert count==item["accepted"] and emit==item["emit"] and reason==item["reason"]
            full=len(inputs[i])+len(result[i])+count
            assert item["kv"]==full
            result[i]+=emit
            if reason not in ("eos","limit"):
                next_round.append(i)
                assert full==len(inputs[i])+len(result[i])-1
            stats.update(rows=len(rows),unused=len(rows)-len(emit),accepted=count,
                         uncommitted_kv=len(draft)-count,committed=len(emit),requests=1)
            lengths[count]+=1
        live=next_round
    assert not live and result==run["output"] and all(result)
    assert stats["rows"]==stats["committed"]+stats["unused"]
    return stats,dict(sorted(lengths.items()))


def report(data):
    assert set(data["cases"])=={"0","1","0,1,2,3"}
    for key,group in data["cases"].items():
        inputs=[data["inputs"][int(i)] for i in key.split(",")]
        assert set(group)=={"base0","model1","model3","lookup3"}
        reference=group["base0"]["output"]
        base=median(x[1] for x in group["base0"]["samples"])
        print("requests",key)
        for name,run in group.items():
            s,hist=audit(run,inputs,data["limit"],data["eos"],name[:-1],int(name[-1]))
            first=[next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),
                        min(len(a),len(b)) if len(a)!=len(b) else None)
                   for a,b in zip(reference,run["output"],strict=True)]
            samples=run["samples"]
            assert len(samples)==5
            for rec in samples:
                assert len(rec)==6 and all(isfinite(x) and x>=0 for x in rec)
                assert rec[1]>=sum(rec[3:])-1e-4
            # Display one coherent run, the one with median decode time.
            t=sorted(samples,key=lambda r:r[1])[2]
            ms=lambda x: round(x/1000,3)
            total=median(a+b for a,b,*_ in samples)
            print(name,"rounds",len(run["trace"]),"first_diff",first,
                  "KV bytes",run["kv_bytes"],"peak MiB",round(t[2]/2**20,2))
            print("counts",dict(s),"accepted histogram",hist)
            print("ms median",ms(t[1]),"range",ms(min(x[1] for x in samples)),ms(max(x[1] for x in samples)),
                  "stages",list(map(ms,t[3:])),"with prefill",ms(total),
                  "tokens/s",round(s["committed"]*1e6/t[1],2),
                  "time ratio",round(base/t[1],4))


    for method in data["cases"]["1"]:
        single=data["cases"]["1"][method]["output"][0]
        batch=data["cases"]["0,1,2,3"][method]["output"][1]
        pos=next((i for i in range(min(len(single),len(batch)))
                  if single[i]!=batch[i]),min(len(single),len(batch)))
        print("cross batch",method,"valley common",pos,"next",single[pos:pos+1],batch[pos:pos+1])
    for key,j in [("1",0),("0,1,2,3",1)]:
        # Map each active row back to its original request, even after peers retire.
        live=list(range(len(key.split(","))))
        valley=[]
        for step in data["cases"][key]["model3"]["trace"]:
            for owner,row in zip(live,step,strict=True):
                if owner==j:
                    valley.append(row)
            live=[k for k,row in zip(live,step) if row["reason"] not in ("eos","limit")]
        print("valley model3",key,"rounds",len(valley),"accepted",sum(r["accepted"] for r in valley))


if __name__=="__main__":
    report(json.loads((Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"pair.json").read_text()))
