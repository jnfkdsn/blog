"""Parent measures subprocess lifetime. Child brackets synchronous calls and backend entry."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns as clock


def ms(start):
    return round((clock()-start)/1e6, 4)


def child(tag):
    import torch
    from torch._dynamo.utils import counters
    from torch._inductor import config
    from cuts import residual
    from probe import environment, root

    if tag=="toggle":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    with torch.no_grad(), config.patch({"fx_graph_cache": True, "fx_graph_remote_cache": False,
                                       "triton.cudagraphs": False}):
        visits = []
        def backend(gm, inputs):
            start = clock()
            run = torch._inductor.compile(gm, inputs)
            visits.append(ms(start))
            return run

        def stats():
            return {k: v for k, v in counters["inductor"].items() if k.startswith("fxgraph_cache")}

        torch.manual_seed(363)
        def inputs(n):
            return [torch.randn(n, 2048, device="cuda", dtype=torch.bfloat16) for _ in range(2)] + [
                torch.randn(2048, device="cuda")]
        args = {n: inputs(n) for n in (32, 48)}
        references = {n: residual(*a) for n, a in args.items()}
        torch.cuda.synchronize()
        setup = clock()
        fn = torch.compile(residual, backend=backend, fullgraph=True, dynamic=False)
        setup_ms = ms(setup)
        records = []
        for n in (32, 32, 48, 32, 48):
            before, count = stats(), len(visits)
            torch.cuda.synchronize()
            start = clock()
            y = fn(*args[n])
            torch.cuda.synchronize()
            elapsed = ms(start)
            after = stats()
            torch.testing.assert_close(y, references[n], rtol=.02, atol=.001)
            change = {k:v-before.get(k,0) for k,v in after.items() if v!=before.get(k,0)}
            records.append(dict(n=n, elapsed_ms=elapsed, backend_ms=visits[count:], delta=change))
        (root/(tag+".json")).write_text(json.dumps(dict(env=environment(), setup_ms=setup_ms, reduction=flag,
                                                         calls=records), indent=2)+"\n")


def parent():
    root = Path(os.environ.get("RUN_DIR", "runs/partition")).resolve()
    cache = root/"local"
    cache.mkdir(exist_ok=False, parents=True)
    records = []
    for tag, store in [("empty", "a"), ("shared", "a"), ("separate", "b"),
                       ("toggle", "a"), ("restore", "a")]:
        d = cache/store
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(d/"inductor"),
                   TRITON_CACHE_DIR=str(d/"triton"), TORCHINDUCTOR_COMPILE_THREADS="1",
                   TORCH_LOGS="+inductor,recompiles")
        with (root/(tag+".log")).open("x") as log:
            start = clock()
            subprocess.run([sys.executable, __file__, tag], check=True, env=env, stderr=log)
            elapsed = ms(start)
        r = json.loads((root/(tag+".json")).read_text())
        keys = sorted(p.parent.name for p in (d/"inductor/fxgraph").glob("*/*/*") if p.is_file())
        records.append(dict(tag=tag, process_ms=elapsed, files=keys, **r))
        print(tag, elapsed, [c["elapsed_ms"] for c in r["calls"]], [c["delta"] for c in r["calls"]])
    with (root/"cold.json").open("x") as f:
        json.dump(records, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv)==1:
        parent()
    else:
        child(sys.argv[1])
