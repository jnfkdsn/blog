"""Single-process vLLM V1, eager or piecewise replays of the same local Qwen3."""

import os

os.environ.update(
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_USE_V1="1",
    VLLM_USAGE_STATS_ENABLED="0",
    VLLM_NO_USAGE_STATS="1",
    DO_NOT_TRACK="1",
    HF_HUB_OFFLINE="1",
    VLLM_ATTENTION_BACKEND="FLASH_ATTN",
    TOKENIZERS_PARALLELISM="false",
    VLLM_HOST_IP="127.0.0.1",
    OMP_NUM_THREADS="1",
    TORCHINDUCTOR_COMPILE_THREADS="1",
)

from pathlib import Path
from time import perf_counter_ns
import json
import torch
import vllm
from vllm import LLMEngine, EngineArgs, SamplingParams
from vllm.compilation.counter import compilation_counter
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

out = Path(os.environ["RUN_DIR"])
out.mkdir(exist_ok=True, parents=True)
model = Path(os.environ["Q3"])
revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def make(prefix, sizes, compiled=True):
    assert vllm.__version__ == "0.11.2"
    assert model.is_dir(), "Set Q3 to the local Qwen3-1.7B checkpoint."
    options = dict(
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        block_size=16,
        kv_cache_memory_bytes=160 * 1024**2,
        gpu_memory_utilization=0.60,
        seed=17,
        dtype="bfloat16",
        enable_prefix_caching=prefix,
        async_scheduling=False,
        disable_log_stats=True,
        enforce_eager=not compiled,
    )
    if compiled:
        options["compilation_config"] = dict(
            mode=3,
            backend="inductor",
            compile_sizes=[],
            cudagraph_mode="PIECEWISE" if sizes else "NONE",
            cudagraph_capture_sizes=sorted(sizes) or None,
            cudagraph_num_of_warmups=1,
        )
    info = dict(
        revision=revision,
        vllm=vllm.__version__,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        block=16,
        sizes=sorted(sizes),
        compiled=compiled,
        prefix=prefix,
    )
    start = perf_counter_ns()
    engine = LLMEngine.from_engine_args(EngineArgs(model=str(model), **options))
    torch.cuda.synchronize()
    info.update(
        init_ms=(perf_counter_ns() - start) / 1e6,
        counters=vars(compilation_counter).copy(),
        alloc=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
    )
    print("ready", info, flush=True)
    return engine, info


def add(engine, name, ids, n):
    engine.add_request(
        name,
        {"prompt_token_ids": ids},
        SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, detokenize=False),
    )


def close(engine):
    engine.engine_core.shutdown()
    cleanup_dist_env_and_memory()


def save(name, data):
    with (out / (name + ".json")).open("x") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
