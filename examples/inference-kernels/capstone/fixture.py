"""One causal BF16 query per request, 16 heads, paged NHD, FlashInfer 0.5.2."""
import json
import math
import os
import sys
from importlib.metadata import version
from itertools import accumulate
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "attention"))
from measure import graph, sample, wall, preflight, torch, launches
from plan import Base, metadata, integers

OUT = Path(os.environ.get("CAP_OUT", HERE.parent / "runs" / "capstone"))
OUT.mkdir(exist_ok=True, parents=True)
assert version("flashinfer-python") == "0.5.2"


def save(name, **fields):
    prop = torch.cuda.get_device_properties(0)
    env = dict(gpu=prop.name, sms=prop.multi_processor_count, cc=[prop.major, prop.minor],
               cuda=torch.version.cuda, torch=str(torch.__version__), fa=version("flashinfer-python"))
    (OUT / (name + ".json")).write_text(json.dumps(
        dict(env=env, **fields), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class Scene:
    def __init__(self, lengths):
        self.lengths = lengths
        self.pages = [(n+15)//16 for n in lengths]
        n = sum(self.pages)
        self.q = torch.randn((len(lengths),16,128), device="cuda", dtype=torch.bfloat16)
        self.kv = torch.randn((n,2,16,8,128), device="cuda", dtype=torch.bfloat16)
        order = torch.randperm(n, generator=torch.Generator().manual_seed(728)).tolist()
        self.tables = []
        for k, size in zip(lengths, self.pages):
            self.tables.append(order[:size])
            order = order[size:]
            self.kv[self.tables[-1][-1], :, (k-1)%16+1:] = torch.nan

    def args(self, ids):
        pages = [self.pages[i] for i in ids]
        return [integers(x) for x in (range(len(ids)+1), list(accumulate(pages,initial=0)),
                [p for i in ids for p in self.tables[i]], [(self.lengths[i]-1)%16+1 for i in ids])]

    def oracle(self, i):
        pair = self.kv[self.tables[i]].transpose(1,2).reshape(-1,2,8,128)[:self.lengths[i]]
        return reference(self.q[i], pair)


def reference(q, pair):
    k, v = pair.double().unbind(1)
    scores = torch.einsum("hd,thd->ht", q.double(), k.repeat_interleave(2,1))/math.sqrt(128)
    y = torch.einsum("ht,thd->hd", scores.softmax(-1), v.repeat_interleave(2,1))
    return y, scores.logsumexp(-1)


def metrics(y, z, gold):
    ref, lse = gold
    errors = dict(y=(y-ref).abs().max().item(), ln=(z.double()*math.log(2)-lse).abs().max().item())
    assert math.isfinite(errors["y"]) and math.isfinite(errors["ln"])
    return errors


def bits(a,b):
    assert a.shape == b.shape and a.dtype == b.dtype
    tp = {2:torch.int16,4:torch.int32}[a.element_size()]
    return int((a.contiguous().view(tp)!=b.contiguous().view(tp)).sum())


class Plan:
    def __init__(self, scene, ids, options, cls=Base):
        self.buf = torch.empty(32<<20, device="cuda", dtype=torch.uint8)
        self.op = cls(self.buf,"NHD",backend="fa2")
        args = scene.args(ids)
        q = scene.q[list(ids)]
        self.prepare = lambda: self.op.plan(*args,16,8,128,16,causal=True,
                             q_data_type=q.dtype, kv_data_type=q.dtype, **options)
        self.prepare()
        self.desc = metadata(self.op)
        self.call = lambda: self.op.run_return_lse(q, scene.kv)
        self.fast = lambda: self.op.run(q, scene.kv)


def sample_checked(plans, refs, rounds):
    """Keep the last run() output in each timed graph. No checks in the graph."""
    last = {}
    def capture(name, plan):
        def invoke():
            last.pop(name, None)
            last[name] = plan.fast()
        return graph(invoke)

    graphs = {k:capture(k,p) for k,p in plans.items()}
    for out in last.values():
        out.fill_(torch.nan)  # Replays must actually write the output.
    times = sample(graphs, rounds=rounds)
    checks = {}
    for k, p in plans.items():
        replay = last[k].clone()
        eager = p.fast().clone()
        y, z = p.call()
        assert y.shape == eager.shape == replay.shape == (len(refs), 16, 128)
        assert z.shape == (len(refs), 16)
        rows = []
        for i, gold in enumerate(refs):
            # The two calls to run() have no LSE output.
            err = metrics(y[i], z[i], gold)
            for key, out in (("run", eager), ("replay", replay)):
                err[key] = (out[i].double()-gold[0]).abs().max().item()
                err[key+"_bits"] = bits(out[i], y[i])
                assert err[key] < .005 and err[key+"_bits"] == 0, (k, i, err)
            assert err["y"] < .005 and err["ln"] < .01, (k, i, err)
            rows.append(err)
        checks[k] = dict(width=p.desc["width"], tasks=p.desc["tasks"], rows=rows)
    return times, checks


def options(width):
    return {} if width=="auto" else (dict(disable_split_kv=True) if width=="whole"
                                       else dict(fixed_split_size=int(width)))
