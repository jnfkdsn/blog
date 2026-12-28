"""CPU only. Exercise the installed vLLM 0.11.2 dispatcher without constructing an engine."""
import os
import json
from types import SimpleNamespace
from pathlib import Path
import vllm
from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher, CUDAGraphMode, BatchDescriptor


def collect():
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            is_attention_compiled_piecewise=lambda:True,
            cudagraph_capture_sizes=[2,4,8]),
        scheduler_config=SimpleNamespace(max_num_seqs=4), lora_config=None)
    policy = config.compilation_config.cudagraph_mode
    routes = CudagraphDispatcher(config)
    cases = []

    def test(n, same, cascade=False, lora=False):
        key = BatchDescriptor(n,same,lora)
        mode, used = routes.dispatch(key,use_cascade_attn=cascade)
        cases.append(dict(ready=routes.keys_initialized, key=key, cascade=cascade,
                          mode=mode.name,used=used))
    test(4,True)
    routes.initialize_cudagraph_keys(policy,uniform_decode_query_len=1)
    for key in ((4,True),(4,False),(4,True,True),(8,False),(5,False),
                (4,True,False,True)):
        test(*key)
    return dict(vllm=vllm.__version__,policy=policy.name,
                keys={m.name:sorted(s) for m,s in routes.cudagraph_keys.items()},
                cases=cases)


if __name__ == "__main__":
    result = collect()
    print(result)
    root = Path(os.environ.get("RUN_DIR","runs/graphs"))
    root.mkdir(exist_ok=True,parents=True)
    with (root/"dispatch.json").open('x') as w:
        json.dump(result,w,indent=2)
        w.write("\n")
