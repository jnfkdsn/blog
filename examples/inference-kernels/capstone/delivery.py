"""Hot attention, full first block, 28-layer graph, and a freshly planned, published decode."""
import random
import sys
import time
from fixture import torch,preflight,save,median,metadata
from rounds import Run, get, REV
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def once(fn):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = fn()
    torch.cuda.synchronize()
    return round((time.perf_counter_ns()-start)/1000,2),result


def capture(fn):
    for _ in range(4):
        y = fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        out = fn()
    g.replay()
    assert torch.equal(out,y)
    return g,out


def paired(fs,n,repeat=0):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rng = random.Random(1919)
    out = {k:[] for k in fs}
    order = []
    for f in fs.values():
        f()
    torch.cuda.synchronize()
    for i in range(n):
        ks = list(fs)
        rng.shuffle(ks)
        order.append(ks[0])
        for key in ks:
            if repeat:
                a,b = events
                a.record()
                for _ in range(repeat):
                    fs[key]()
                b.record()
                b.synchronize()
                us = round(1000*a.elapsed_time(b)/repeat,3)
            else:
                us,_ = once(fs[key])
            out[key].append(us)
    print([median(x) for x in out.values()],flush=True)
    return dict(first=order,us=out)


def branch(graphs,aux,kind):
    # Fork after the same ready event. No alias of inputs, scratch, outputs or streams.
    stream = torch.cuda.current_stream()
    other = torch.cuda.Stream()
    ready,a,b,join = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    def run(g,parallel):
        ready.record()
        if parallel:
            other.wait_event(ready)
        g.replay()
        a.record()
        if parallel:
            with torch.cuda.stream(other):
                aux.replay()
                b.record()
            stream.wait_event(b)
        else:
            aux.replay()
            b.record()
        join.record()
        join.synchronize()
        return [round(ready.elapsed_time(z)*1000,3) for z in (a,b,join)]
    modes = [(k,j) for k in graphs for j in (False,True)]
    results = {k+("_fork" if j else "_serial"):[] for k,j in modes}
    rng = random.Random(1981)
    for i in range(26):
        rng.shuffle(modes)
        for k,j in modes:
            row = run(graphs[k],j)
            if i:
                results[k+("_fork" if j else "_serial")].append(row)
    print(kind,{k:[median(a) for a in zip(*v)] for k,v in results.items()},flush=True)
    return results


def test(tag):
    net = get()[0]
    r = Run(net)
    work = {k:torch.empty(64<<20,device="cuda",dtype=torch.uint8) for k in ("native","trial")}

    def decode(k):
        tables = r.reserve(False)
        op,f = r.prepare(k,tables,work[k])
        logits = f(net)
        ids = logits.argmax(-1).tolist()
        r.commit(tables)
        assert not r.store.pool.pending
        return ids
    full = {k:(lambda k=k:decode(k)) for k in work}
    first = {k:once(fn) for k,fn in full.items()}
    assert first["native"][1]==first["trial"][1]
    print(first,flush=True)
    eager = paired(full,31)
    # Below, prepare once and keep the same addresses live. No publication between replays.
    tables = r.reserve(False)
    ops = {k:r.prepare(k,tables,w) for k,w in work.items()}
    setup = paired({k:lambda k=k:r.prepare(k,tables,work[k]) for k in work},25)
    for op,f in ops.values():
        op.plan()
    plan = {k:metadata(op.op) for k,(op,f) in ops.items()}
    model = net.model
    f = ops["native"][1]
    x = model.embed_tokens(f.ids)
    cos,sin = model.rotary_emb(x,f.pos)
    first_block = model.layers[0]
    a = first_block.self_attn
    def qkv():
        z = first_block.input_layernorm(x)
        shape = (len(z),-1,128)
        q = a.q_norm(a.q_proj(z).view(shape))
        k = a.k_norm(a.k_proj(z).view(shape))
        v = a.v_proj(z).view(shape)
        q,k = apply_rotary_pos_emb(q,k,cos[0],sin[0],unsqueeze_dim=1)
        return q,k,v
    def layer(op):
        h = x + a.o_proj(op(0,*qkv()))
        return h + first_block.mlp(first_block.post_attention_layernorm(h))
    q,k,v = qkv()
    views = {}
    for key,(op,f) in ops.items():
        saved = []
        def keep(mod,args):
            saved.append(args[0])
        hook = model.layers[1].input_layernorm.register_forward_pre_hook(keep)
        last = net.lm_head.register_forward_pre_hook(keep)
        ids = f(net).argmax(-1)
        hook.remove()
        last.remove()
        assert torch.equal(layer(op),saved[0]) and ids.tolist()==first[key][1]
        views[key] = dict(attention=capture(lambda:op.read(r.store.kv[0],q)),
                          layer=capture(lambda:layer(op)),step=capture(lambda:f(net).argmax(-1)))
        assert torch.equal(views[key]["step"][1],ids)
    times = {}
    for scope,calls in (("attention",12),("layer",5),("step",1)):
        times[scope] = paired({k:v[scope][0].replay for k,v in views.items()},31,calls)
    # Replay independent jobs with copied inputs. The side job does NOT consume this
    # attention result. An actual dependent lm_head cannot be moved here.
    graphs = {k:v["attention"][0] for k,v in views.items()}
    side_input = saved[1].clone()
    tiny = capture(lambda:a.o_proj(x))
    large = capture(lambda:net.lm_head(side_input).argmax(-1))
    forks = {"proj":branch(graphs,tiny[0],"proj"),"vocab":branch(graphs,large[0],"vocab")}
    assert torch.equal(large[1],ids) and torch.equal(tiny[1],a.o_proj(x))
    for key,(op,f) in ops.items():
        assert torch.equal(views[key]["attention"][1],op.read(r.store.kv[0],q))
    save(tag,rev=REV,first=first,plan=plan,eager=eager,setup=setup,**times,forks=forks)


if __name__=="__main__":
    with torch.inference_mode():
        preflight(5450)
        test(sys.argv[1] if len(sys.argv)>1 else "delivery")
