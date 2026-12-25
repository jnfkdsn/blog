"""Greedy block verification on two local Qwen3 checkpoints. One group per request.
Application: the four-request fixture and its two single-request subsets.
"""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from time import perf_counter_ns
import json
import sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
from measure import load, Qwen3ForCausalLM, AutoTokenizer
from engine.qwen3 import Group, Forward
from engine.speculative import verify

DRAFT = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHT = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
TEXT = [
    "第一行：红色，绿色，蓝色，白色，黑色。第二行：红色，绿色，蓝色，白色，黑色。第三行：",
    "雨停了，山谷里的雾慢慢散去。站在桥上向北望，",
    "def double_items(xs):\n    return [2 * x for x in xs]\n\ndef triple_items(xs):\n    return",
    "The next numbers in the sequence are 1, 2, 3, 4, 5, 6, 7, 8,",
]
N = 24
EOS = (151643,151645)


def models(target, assistant):
    with (assistant/"model.safetensors").open("rb") as f:
        assert file_digest(f,"sha256").hexdigest()==WEIGHT
    for file in ("config.json","tokenizer_config.json","generation_config.json"):
        with (assistant/file).open("rb") as f:
            assert file_digest(f,"sha256").hexdigest()==dict(zip(
                ("config.json","tokenizer_config.json","generation_config.json"),
                ("660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
                 "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
                 "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2")))[file]
    for name in ("tokenizer.json","generation_config.json"):
        assert (target/name).read_bytes()==(assistant/name).read_bytes()
    tok, small = [AutoTokenizer.from_pretrained(f,local_files_only=True) for f in (target,assistant)]
    assert tok.get_vocab()==small.get_vocab() and tok.chat_template==small.chat_template
    assert tok.all_special_ids==small.all_special_ids
    assert set(json.loads((target/"generation_config.json").read_text())["eos_token_id"])==set(EOS)
    net,_,info=load(target)
    meta={k:info[k] for k in ("device","total","revision","parameter_bytes","torch","cuda","transformers")}
    spare = torch.cuda.mem_get_info()[0]
    needed = (assistant/"model.safetensors").stat().st_size + (512<<20)
    if spare < needed:
        raise MemoryError(f"draft + headroom {needed}, available {spare}")
    draft=Qwen3ForCausalLM.from_pretrained(
        assistant,local_files_only=True,dtype=torch.bfloat16,attn_implementation="sdpa"
    ).eval().to("cuda")
    assert net.config.vocab_size==draft.config.vocab_size
    meta.update(draft_revision=DRAFT,draft_bytes=sum(p.nbytes for p in draft.parameters()),
                vocab=len(tok),dtype="bfloat16",output_rows=net.config.vocab_size)
    return net,draft,tok,meta


def tick():
    torch.cuda.synchronize()
    return perf_counter_ns()


def lookup(history, k):
    # Longest matching suffix, nearest complete occurrence with a successor.
    for n in range(min(8,len(history)-1),0,-1):
        for start in range(len(history)-n-1,-1,-1):
            if history[start:start+n]==history[-n:]:
                return history[start+n:start+n+k]
    return []


@dataclass
class Query:
    ids:list
    t:Group
    d:Group | None
    past:int
    old:int
    out:list
    ended:bool=False


def run(net, small, prompts, method, width):
    torch.cuda.reset_peak_memory_stats()
    start=tick()
    batch=[]
    for prompt in prompts:
        ids=torch.zeros(1,len(prompt)+N,device="cuda",dtype=torch.long)
        ids[0,:len(prompt)]=torch.tensor(prompt,device="cuda")
        t=Group.allocate(net,ids)
        d=Group.allocate(small,ids.clone()) if method=="model" else None
        batch.append(Query(prompt.copy(),t,d,len(prompt)-1,len(prompt)-1,[]))
    Forward([(r.t,0,r.past) for r in batch],"none")(net)
    if method=="model":
        Forward([(r.d,0,r.old) for r in batch],"none")(small)
    ready=tick()
    trail=[]
    while (live:=[r for r in batch if not r.ended]):
        ts=tick()
        lengths=[min(width,N-len(r.out)) for r in live]
        if method=="model":
            # A full acceptance can leave the last accepted candidate unread
            # by the assistant. Catch up before proposing the next one.
            for j in range(max(lengths)):
                current=[r for r,k in zip(live,lengths) if j<k]
                f=Forward([(r.d,r.old,r.past+j+1) for r in current])
                next_ids=f(small).argmax(-1)
                for r,x in zip(current,next_ids):
                    r.old=r.past+j+1
                    r.d.ids[0,r.old].copy_(x)
                    r.t.ids[0,r.old].copy_(x)
            proposed=[r.t.ids[0,r.past+1:r.past+1+k].tolist() for r,k in zip(live,lengths)]
        else:
            proposed=[lookup(r.ids,k) if k else [] for r,k in zip(live,lengths)]
            for r,d in zip(live,proposed):
                if d:
                    r.t.ids[0,r.past+1:r.past+1+len(d)]=torch.tensor(d,device="cuda")
        dt=tick()
        f=Forward([(r.t,r.past,r.past+len(d)+1) for r,d in zip(live,proposed)],"all")
        rows=f(net).argmax(-1).tolist()
        vt=tick()
        base=0
        trace=[]
        for r,d in zip(live,proposed):
            block=rows[base:base+len(d)+1]
            base+=len(block)
            # Stop on either EOS even when it is not the proposal.
            decision=verify(d,block,N-len(r.out),EOS)
            r.out.extend(decision.tokens)
            r.ids.extend(decision.tokens)
            r.past+=decision.keep
            r.ended=decision.pending is None
            if not r.ended:
                assert r.past+1==len(r.ids)
                r.t.ids[0,r.past]=decision.pending
                if r.d is not None:
                    r.old=min(r.old,r.past)
                    assert r.past-r.old in (0,1)
                    r.d.ids[0,r.past]=decision.pending
            trace.append(dict(draft=d,target=block,accepted=decision.accepted,
                              emit=decision.tokens,reason=decision.reason,kv=r.past))
        assert base==len(rows)
        end=tick()
        trail.append(dict(plan=trace,us=[(x-y)/1000 for x,y in ((dt,ts),(vt,dt),(end,vt))]))
    finish=tick()
    return dict(output=[r.out for r in batch],trail=trail,prefill_us=(ready-start)/1000,
                decode_us=(finish-ready)/1000,peak=torch.cuda.max_memory_allocated(),
                kv_bytes=sum(r.t.store.nbytes+(r.d.store.nbytes if r.d else 0) for r in batch))


def shorten(rec):
    return [rec["prefill_us"],rec["decode_us"],rec["peak"],
            *[sum(t["us"][i] for t in rec["trail"]) for i in range(3)]]


@torch.inference_mode()
def main(target,assistant):
    net,draft,tok,meta=models(target,assistant)
    ids=[tok.encode(s,add_special_tokens=False) for s in TEXT]
    cases={}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for which in [[0],[1],[0,1,2,3]]:
            data={}
            prompts=[ids[i] for i in which]
            modes=[("base",0),("model",1),("model",3),("lookup",3)]
            for rep in range(6):
                for method,k in modes:
                    name=method+str(k)
                    trial=run(net,draft,prompts,method,k)
                    if not rep:
                        data[name]=dict(output=trial["output"],kv_bytes=trial["kv_bytes"],
                                        trace=[t["plan"] for t in trial["trail"]],samples=[])
                    else:
                        assert trial["output"]==data[name]["output"]
                        assert [t["plan"] for t in trial["trail"]]==data[name]["trace"]
                        data[name]["samples"].append(shorten(trial))
                modes=modes[1:]+modes[:1]
            cases[",".join(map(str,which))]=data
            print("completed",which,file=sys.stderr,flush=True)
    print(json.dumps(dict(meta=meta,inputs=ids,limit=N,eos=EOS,cases=cases),
                     allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
