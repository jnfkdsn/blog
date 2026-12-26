"""Compare 7 vs 8. Use synthetic inputs or the optional chapter 50 model."""
from pathlib import Path
import argparse
import importlib.util
import json
import statistics
import sys
import tempfile
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from torch.nn.attention import sdpa_kernel, SDPBackend


def profile(call):
    call()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as p:
        out = call()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "events.json"
        p.export_chrome_trace(str(f))
        events = json.loads(f.read_text())["traceEvents"]
    for event in events:
        if event.get("cat") == "kernel":
            info = event["args"]
            print(info.get("grid"), info.get("block"), info.get("registers per thread"), event["name"])
    return out


def measure(call, loops):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(loops):
        call()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / loops


def probe(q, k, v):
    tensors = [q[:, :, None, :].contiguous(), k.contiguous(), v.contiguous()]
    print("inputs", [list(t.shape) for t in tensors])
    # Keep exact same base, stride and payload for first seven in both calls.
    frozen = [t[:7].clone() for t in tensors]
    for t in tensors:
        t[7].zero_()
    Q, K, V = [x.float() for x in frozen]
    def fp32(y):
        return y.repeat_interleave(3, dim=1)
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = ((Q @ fp32(K).transpose(-2, -1) / 8).softmax(-1) @ fp32(V))
    calls, outputs, graphs = {}, {}, {}
    for b in (7,8):
        inputs = tuple(t[:b] for t in tensors)
        def run(args=inputs):
            return sdpa(*args, enable_gqa=True)
        y = profile(run)
        print("size", b, "vs fp32", (y[:7].float()-ref).abs().max().item())
        torch.testing.assert_close(y[:7].float(), ref, atol=.005, rtol=.01)
        calls[b] = run
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run()
        out.fill_(torch.nan)
        graph.replay()
        assert torch.equal(out, y)
        graphs[b] = graph
        outputs[b] = out
    a, b = outputs[7].clone(), outputs[8][:7].clone()
    print("across sizes", int((a!=b).sum()), float((a.float()-b.float()).abs().max()))
    for t in tensors:
        t[7].fill_(1.)
    graphs[8].replay()
    assert torch.equal(outputs[8][:7], b) and (outputs[8][7] == 1).all()
    for t in tensors:
        t[7].zero_()
    pairs = {}
    for label, methods in [('eager',calls), ('replay',{i:g.replay for i,g in graphs.items()})]:
        for x in methods.values():
            measure(x, 200)
        raw = []
        for i in range(32):
            order = (7,8) if i%2==0 else (8,7)
            us = {size:measure(methods[size],100) for size in order}
            raw.append([us[7],us[8]])
        pairs[label] = raw
        print(label,"median us per call",*[statistics.median(x) for x in zip(*raw)],
              "delta 8-7", statistics.median(y-x for x,y in raw),"8 faster", sum(y<x for x,y in raw))
    assert all(torch.equal(x[:7],w) for x,w in zip(tensors,frozen))
    print(json.dumps(pairs))


@torch.inference_mode()
def main(args):
    print(torch.__version__, torch.cuda.get_device_name(), file=sys.stderr)
    torch.cuda.set_stream(torch.cuda.Stream())
    if args.weights:
        sys.path.insert(0, str(args.transfer))
        from capture_dense import REV, Forward, Group, load, tokens, fill
        if torch.cuda.mem_get_info()[0] <= (3<<30):
            raise RuntimeError("This variant needs over 3 GiB free")
        net = load(args.weights)
        source = "SmolLM2-360M "+REV+" layer 0"
    else:
        torch.manual_seed(412)
        source = "synthetic"
    def compare(q,k,v):
        if args.timeline:
            # Avoid shadowing the standard library's trace module.
            path = Path(__file__).with_name("trace.py")
            spec = importlib.util.spec_from_file_location("first_layer_trace", path)
            reader = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(reader)
            rec = reader.capture(q[:,:,None,:], k, v, source)
            print(json.dumps(rec,indent=1))
        else:
            print(source)
            probe(q,k,v)

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if not args.weights:
            q=torch.randn(8,15,64,dtype=torch.bfloat16,device="cuda")
            k,v=torch.randn(2,8,5,2177,64,dtype=q.dtype,device="cuda").unbind()
            compare(q, k, v)
            return
        g = Group.allocate(net, tokens(0, 8, 2177))
        fill(net, g, 2176, 256)
        def check(layer, q, k, v):
            ks, vs = g.store[layer].unbind()
            ks[:, :, 2176].copy_(k)
            vs[:, :, 2176].copy_(v)
            if layer == 0:
                # probe zeros the eighth row, so pass private copies.
                compare(q.clone(), ks.clone(), vs.clone())
            return sdpa(q[:,:,None,:],ks,vs,enable_gqa=True).reshape(8,-1)
        Forward([(g,2176,2177)], paged=check)(net)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=Path,help="local SmolLM2-360M directory, requires chapter 50 files")
    p.add_argument("--transfer",type=Path,default=Path(__file__).resolve().parents[1]/"inference-systems/transfer")
    p.add_argument("--timeline",action="store_true",help="capture 8 vs 4+4 (chapter 1) instead")
    main(p.parse_args())
