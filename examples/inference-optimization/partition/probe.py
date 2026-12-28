"""PyTorch 2.9 CUDA probes. All files go into a new RUN_DIR."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config
from torch._inductor.compile_fx import compile_fx, compile_fx_inner
from torch._inductor.graph import GraphLowering

root = Path(os.environ.get("RUN_DIR", "runs/partition"))
root.mkdir(parents=True, exist_ok=True)


def environment():
    return dict(torch=torch.__version__, commit=torch.version.git_version,
                gpu=torch.cuda.get_device_name(), sms=torch.cuda.get_device_properties(0).multi_processor_count)


def save(name, data):
    with (root / (name+".json")).open("x") as h:
        json.dump(dict(env=environment(), data=data), h, indent=2, allow_nan=False)
        h.write("\n")


def trace(label, call):
    """Probe an already-warm call. Keep timings out of this trace."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        result = call()
        torch.cuda.synchronize()
    log = root / (label+".trace")
    prof.export_chrome_trace(str(log))
    events = json.loads(log.read_text())["traceEvents"]
    kernels = []
    for e in events:
        if e.get("cat") == "kernel":
            a = e["args"]
            kernels.append(dict(name=e["name"].split("<")[0].split("::")[-1][-140:],
                                grid=a["grid"], block=a["block"], stream=a["stream"]))
    assert kernels, "no CUDA kernel events in "+str(log)
    return result, kernels


def wrapper(code):
    body = code.split("def call(self, args):")[-1].split("def call(args):")[-1]
    if body == code:
        raise ValueError("unrecognized wrapper, inspect generated file")
    body = body.split("\nrunner =")[0].split("\n\ndef ")[0]
    return "\n".join(line.rstrip() for line in body.splitlines()
                     if line.strip() and not line.strip().startswith("#"))


def lower(gm, inputs, label, log):
    """Collect the Dynamo input, post-AOT operations and generated call site."""
    item = dict(captured=gm.code.strip(), lowered=[], wrappers=[])
    log.append(item)

    def inner(graph, args, **kw):
        item["lowered"].append(graph.code.strip())
        return compile_fx_inner(graph, args, **kw)

    def generated(code):
        path = root / f"{label}-{len(item['wrappers'])}.py"
        path.write_text(code)
        item["wrappers"].append(wrapper(code))

    with config.patch({"fx_graph_cache": False, "fx_graph_remote_cache": False,
                       "triton.cudagraphs": False}), patch.object(GraphLowering, "save_output_code", generated):
        result = compile_fx(gm, list(inputs), inner_compile=inner)
    assert item["wrappers"], "need fresh code generation"
    return result
