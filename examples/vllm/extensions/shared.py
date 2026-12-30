"""Single-rank vLLM 0.36.0 in a local process. Only collection needs CUDA."""

import json
import os
from pathlib import Path

os.environ.update(
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_DO_NOT_TRACK="1",
    HF_HUB_OFFLINE="1",
    VLLM_NO_USAGE_STATS="1",
    VLLM_HOST_IP="127.0.0.1",
    TOKENIZERS_PARALLELISM="false",
)
import torch
import vllm


def options(model, **overrides):
    if vllm.__version__ != "0.36.0" or not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("Use the pinned vLLM, CUDA and Python without -O.")
    return (
        dict(
            model=str(model.resolve(strict=True)),
            max_model_len=256,
            max_num_batched_tokens=256,
            max_num_seqs=4,
            block_size=16,
            dtype="bfloat16",
            gpu_memory_utilization=0.53,
            kv_cache_memory_bytes=96 * 2**20,
            async_scheduling=False,
            enable_prefix_caching=False,
            enforce_eager=True,
            seed=17,
            disable_log_stats=True,
        )
        | overrides
    )


def runner(llm):
    return (
        llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner
    )


def save(root, tag, **record):
    root.mkdir(exist_ok=True, parents=True)
    if torch.cuda.is_initialized():
        record.update(
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            version=vllm.__version__,
        )
    with (root / (tag + ".json")).open("x") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print("saved", tag)


def delta(x, y):
    a, b = x.float(), y.float()
    diff = (a - b).abs()
    return dict(
        peak=float(diff.max()), rel=float(diff.norm() / b.norm().clamp_min(1e-12))
    )


def hook(obj, name, tap):
    original = getattr(obj, name)
    setattr(obj, name, lambda *a, **kw: tap(original, *a, **kw))


def tensors(filename):
    return torch.load(filename, map_location="cpu", weights_only=True)


def memory():
    torch.cuda.synchronize()
    return [torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()]


BASE = Path(__file__).resolve().parents[1] / "runs/extensions"
