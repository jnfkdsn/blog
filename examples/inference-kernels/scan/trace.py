"""Separate Triton launches (not a timeline). Compare a large finite gate against FP64."""

import json
import sys
from triton.compiler.compiler import CompiledKernel
import torch
import triton
from fla_device import inputs, oracle, pair, chunk, recurrent
from device import device


def names(fn):
    fn()
    seen = []
    hook = triton.knobs.runtime.launch_enter_hook

    def collect(meta):
        seen.append(meta.get()["name"])

    # In Triton 3.5 the public launch hook exposes the name, but not the grid.
    # Observe the grid passed to the Python method without modifying the compiler.
    launches = []

    def observe(frame, event, arg):
        if event == "call" and frame.f_code is CompiledKernel.launch_metadata.__code__:
            kernel = frame.f_locals["self"]
            launches.append(
                dict(
                    name=kernel.name,
                    grid=list(frame.f_locals["grid"]),
                    warps=kernel.metadata.num_warps,
                )
            )

    previous = sys.getprofile()
    hook.add(collect)
    sys.setprofile(observe)
    try:
        fn()
    finally:
        sys.setprofile(previous)
        hook.remove(collect)
    assert seen and seen == [x["name"] for x in launches]
    return seen, launches


@torch.inference_mode()
def main():
    rec = {"device": device(1800), "triton": triton.__version__}
    q, k, v, g, beta, h = inputs(1, 129)
    opts = dict(g=g, beta=beta, initial_state=h, output_final_state=True)
    calls = dict(
        single=lambda: recurrent(q, k, v, **opts),
        b32=lambda: chunk(q, k, v, chunk_size=32, **opts),
        b64=lambda: chunk(q, k, v, chunk_size=64, **opts),
    )
    rec["names"], rec["launches"] = {}, {}
    for s, f in calls.items():
        rec["names"][s], rec["launches"][s] = names(f)
    g[:, 1:3] = -80.0
    g[:, 3] = -0.25
    expected = oracle(q, k, v, g, beta, h)
    for key, f in calls.items():
        out, ht = f()
        rec[key] = pair((out, ht), expected)
        rec[key + "_fourth"] = pair((out[:, 3],), (expected[0][:, 3],))[0]
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
