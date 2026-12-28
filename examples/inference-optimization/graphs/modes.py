"""Real Qwen3 tail, same static input protocol, 2 x 2 plus a split replay."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns
import torch
from torch._inductor import config
from collect_graphs import course, save, launches
from qwen import collect, Tail, Qwen3ForCausalLM, Tokenizer, first


def capture(f):
    # At least three side stream warm-ups. Submit once before a downstream capture.
    for _ in range(3):
        f()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        output = f()
    def run():
        g.replay()
        return output
    return run,run()


def measure(functions,stage,rounds=15,count=16):
    # Rotate the starting point. One pair of timestamps encloses a whole group.
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    b.record()
    b.synchronize()
    names = list(functions)
    times = {name:[] for name in names}
    for i in range(rounds):
        shift = i % len(names)
        for name in names[shift:]+names[:shift]:
            call = functions[name]
            torch.cuda.synchronize()
            start = perf_counter_ns()
            a.record()
            for k in range(count):
                if stage is not None:
                    stage(k%2)
                out = call()
            b.record()
            b.synchronize()
            host = (perf_counter_ns()-start)/1000
            times[name].append([a.elapsed_time(b)*1000/count,host/count])
    return dict(calls=count,values=times)


@torch.no_grad()
def main(storage_only=False):
    torch.manual_seed(902)
    root = Path(os.environ['Q3'])
    model = Qwen3ForCausalLM.from_pretrained(root, local_files_only=True,dtype=torch.bfloat16,
                                            attn_implementation='sdpa').eval().cuda()
    tails, blocks, gold, schedule = collect(model,Tokenizer.from_file(str(root/'tokenizer.json')))
    assert [t['take'] for t in schedule['turns']] == [[0,3],[2,3]]
    del blocks
    head = Tail(model)
    submissions = []
    def backend(gm, inputs):
        submissions.append(gm.code.strip())
        return torch._inductor.compile(gm,inputs)
    compiled = torch.compile(head,backend=backend,dynamic=False,fullgraph=True)
    x,take = [t.clone() for t in tails[0]]
    def stage(i):
        x.copy_(tails[i][0])
        take.copy_(tails[i][1])
    def ordinary():
        return head(x,take)
    def optimized():
        return compiled(x,take)
    whole,hold = capture(ordinary)
    both,compiled_hold = capture(optimized)

    if storage_only:
        # Separate process. Do not alter the historical timing protocol.
        evidence = {}
        for label, run, output in (("graph", whole, hold), ("both", both, compiled_hold)):
            def describe(t):
                return dict(shape=list(t.shape), stride=list(t.stride()), offset=t.storage_offset(),
                            dtype=str(t.dtype), visible=t.numel()*t.element_size(),
                            storage=t.untyped_storage().nbytes())

            stage(0)
            first_ab = run()
            view = first_ab[0]
            saved = view.clone()
            stage(1)
            current = run()
            assert first_ab.data_ptr() == output.data_ptr() == current.data_ptr()
            assert torch.equal(current, ordinary() if label=="graph" else optimized())
            assert torch.equal(view, current[0]) and not torch.equal(view, saved)
            evidence[label] = dict(output=describe(current), first=describe(view),
                                   snapshot=describe(saved), changed=int((view!=saved).sum()))
        assert len(submissions)==1
        print(evidence)
        save("storage", dict(model=first.REV, measurements=evidence))
        return

    left,_ = capture(lambda:x.index_select(0,take))
    middle = head.norm(left())
    right,_ = capture(lambda:head.head(middle))
    def pieces():
        selected = left()
        # Eager gap with an explicit out-of-graph copy into right's fixed input.
        middle.copy_(head.norm(selected))
        return right()

    ops = dict(eager=ordinary,compiled=optimized,graph=whole,both=both,pieces=pieces)
    def verify(i):
        ref = gold[i]
        expected = optimized()
        assert (x.data_ptr(),take.data_ptr()) != (tails[i][0].data_ptr(),tails[i][1].data_ptr())
        out = {}
        for name, f in ops.items():
            y = f()
            assert torch.equal(y,expected if name in ("compiled","both") else ref)
            out[name] = [first.distance(a,b) for a,b in zip(y,ref,strict=True)]
        return out

    stage(0)
    ab = verify(0)
    # Retain the old output, a view into it, and a copy. Inputs still describe AB.
    view = hold[0]
    saved = hold[0].clone()
    eager_ca = head(*tails[1])
    stale = whole()
    assert torch.equal(stale,gold[0]) and torch.equal(eager_ca,gold[1])
    old = [first.distance(a,b) for a,b in zip(stale,eager_ca,strict=True)]
    x.copy_(tails[1][0])
    wrong_pick = whole().clone()
    assert torch.equal(wrong_pick,head(x,take))
    take.copy_(tails[1][1])
    ca = verify(1)
    output = dict(same_storage=hold.data_ptr()==view.data_ptr(),snapshot_equal=torch.equal(saved,gold[0][0]),
                  view_equal_ca=torch.equal(view,gold[1][0]),changed=int((saved!=view).sum()),
                  top=[saved.argmax().item(),view.argmax().item()])
    assert output['same_storage'] and output['snapshot_equal'] and output['view_equal_ca']
    assert output['changed'] > 0
    wrong = [first.distance(a,b) for a,b in zip(wrong_pick,gold[1],strict=True)]
    traces = {name:launches(name,call) for name,call in ops.items()}
    for name,n in zip(ops,[0,0,1,1,2],strict=True):
        assert traces[name]['runtime'].count('cudaGraphLaunch')==n
    # Avoid charging tracing or first-use initialization to any timed candidate.
    for f in ops.values():
        for _ in range(10):
            f()
    static = measure(ops,None)
    switching = measure(ops,stage)
    # Take away only the vocabulary projection. Recompile this smaller boundary.
    # A diagnostic intervention, not an estimate by subtracting two medians.
    assert len(submissions)==1
    prefix_fx = []
    def prefix(x,take):
        return head.norm(x.index_select(0,take))
    def build(gm,inputs):
        prefix_fx.append(gm.code.strip())
        return torch._inductor.compile(gm,inputs)
    short = torch.compile(prefix,backend=build,dynamic=False,fullgraph=True)
    pre_e,pre_c = lambda:prefix(x,take),lambda:short(x,take)
    pre_g,_ = capture(pre_e)
    pre_b,_ = capture(pre_c)
    small = dict(eager=pre_e,compiled=pre_c,graph=pre_g,both=pre_b)
    for i in (0,1):
        stage(i)
        assert torch.equal(pre_e(),pre_g()) and torch.equal(pre_c(),pre_b())
    detail = {name:launches("prefix-"+name,call) for name,call in small.items()}
    for name,n in zip(small,[0,0,1,1],strict=True):
        assert detail[name]["runtime"].count("cudaGraphLaunch")==n
    partial = measure(small,stage,rounds=16,count=128)
    assert len(prefix_fx)==len(submissions)==1
    assert torch.equal(whole(),gold[1])
    save('modes',dict(model=first.REV, aligned=json.loads((course/'results/model.json').read_text())
                      ['schedule']==schedule, fx=submissions[0],checks=dict(AB=ab,CA=ca),
                      stale=old,wrong_pick=wrong,output=output,traces=traces,
                      static=static,switching=switching,partial=partial,prefix=detail))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-only",action="store_true",help="measure the two captured outputs without timing")
    args = parser.parse_args()
    torch.cuda.set_stream(torch.cuda.Stream())
    with config.patch({'triton.cudagraphs':False}):
        main(args.storage_only)
