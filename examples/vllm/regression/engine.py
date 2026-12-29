"""Fixed single-rank setup. Run from this directory or via the adjacent scripts."""

import json
import os
from pathlib import Path
import time

BASE = Path(__file__).resolve().parents[1]
PROMPTS = json.loads((BASE / "entry/prompts.json").read_text())
# Scheduling / execution: synchronous or asynchronous, eager or compiled with graphs.
MODES = ("se", "ae", "sg", "ag", "guard")
KV = 512 * 1024**2


def configure(model, mode, budget, root, online=False):
    assert mode in MODES and budget in ("fixed", "total")
    cache = root / "cache"
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING=str(int(online)),
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_DO_NOT_TRACK="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
        VLLM_HOST_IP="127.0.0.1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        VLLM_CACHE_ROOT=str(cache / "vllm"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1",
    )
    import vllm

    if vllm.__version__ != "0.36.0":
        raise RuntimeError("This exercise targets vLLM 0.36.0")
    conf = dict(
        model=str(model.resolve(strict=True)),
        max_model_len=1024,
        max_num_batched_tokens=192,
        max_num_seqs=4,
        block_size=16,
        gpu_memory_utilization=0.47,
        dtype="bfloat16",
        seed=17,
        enable_prefix_caching=True,
        disable_log_stats=True,
        enable_chunked_prefill=True,
        async_scheduling=mode not in ("se", "sg"),
        async_scheduling_depth=2,
        skip_tokenizer_init=not online,
    )
    if mode in ("se", "ae"):
        conf["enforce_eager"] = True
    else:
        conf["compilation_config"] = dict(
            backend="inductor",
            compile_sizes=[],
            custom_ops=["none", "+rotary_embedding"],
            pass_config=dict(enable_qk_norm_rope_fusion=False),
            cudagraph_mode="FULL_AND_PIECEWISE",
            prefill_cudagraph_capture_token_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 192],
            decode_cudagraph_capture_request_sizes=[1, 2, 4],
            cudagraph_num_of_warmups=1,
        )
    if budget == "fixed":
        conf["kv_cache_memory_bytes"] = KV
    if mode == "guard":
        conf["worker_cls"] = "pad_policy.GuardedWorker"
    return conf


def start(model, mode, budget, root, observe=False, reserve=True):
    conf = configure(model, mode, budget, root)
    conf["scheduler_reserve_full_isl"] = reserve
    import torch
    from vllm import LLMEngine, EngineArgs
    from vllm.compilation.counter import compilation_counter as cc

    full = {}
    if observe:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        from vllm.v1.worker import extensible_kv_cache as ext

        size_for = ext.measure_kv_cache_bytes
        within = ext.ExtensibleKVCache.blocks_within

        def profile(**kw):
            value = size_for(**kw)
            full["ext"] = dict(
                **kw,
                allowed=value,
                margin_floor=ext.KV_CACHE_MARGIN_FLOOR_BYTES,
                margin_fraction=ext.KV_CACHE_MARGIN_FRACTION
            )
            return value

        def fit(c, n):
            count = within(c, n)
            full["fit"] = dict(
                capacity=c.capacity_blocks,
                count=count,
                bytes=c.physical_bytes_for(count),
                granule=c.buffer.granularity,
                strides=list(c.segment_strides),
                next_bytes=(
                    int(c.physical_bytes_for(count + 1))
                    if count < c.capacity_blocks
                    else None
                ),
            )
            return count

        ext.measure_kv_cache_bytes = profile
        ext.ExtensibleKVCache.blocks_within = fit
        method = GPUModelRunner.capture_model

        def capture(self, *a, **kw):
            size = method(self, *a, **kw)
            full["profile_capture" if kw.get("profile_only") else "capture_bytes"] = (
                int(size)
            )
            return size

        GPUModelRunner.capture_model = capture
    t = time.perf_counter()
    engine = LLMEngine.from_engine_args(EngineArgs(**conf))
    elapsed = time.perf_counter() - t
    c = engine.engine_core.engine_core
    w = c.model_executor.driver_worker
    r = w.model_runner
    g = engine.vllm_config.compilation_config
    data = dict(
        mode=mode,
        reserve=c.scheduler.scheduler_reserve_full_isl,
        budget=budget,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        startup_s=elapsed,
        worker=type(getattr(w, "worker", w)).__name__,
        runner=type(r).__module__,
        scheduler=type(c.scheduler).__name__,
        depth=c.batch_queue_size,
        graph=g.cudagraph_mode.name,
        compile=g.mode.name if g.mode else str(g.mode),
        aot_loaded=cc.num_aot_artifacts_loaded,
        aot_compiled=cc.num_aot_compiles,
        blocks=c.scheduler.kv_cache_manager.block_pool.num_gpu_blocks,
        util=conf["gpu_memory_utilization"],
        fixed_bytes=conf.get("kv_cache_memory_bytes"),
        **full
    )
    if observe:
        data["memory"] = dict(
            extensible=w.cache_config.enable_extensible_kv_cache,
            consumed=int(getattr(w, "total_consumed", 0) or 0),
            free=int(w.init_snapshot.free_memory),
            device=int(w.init_snapshot.total_memory),
            requested=int(w.requested_memory),
            weights=int(r.model_memory_usage),
            estimated=int(getattr(w, "cudagraph_memory_estimate", 0) or 0),
            available=int(getattr(w, "available_kv_cache_memory_bytes", 0) or 0),
            peak_headroom=int(getattr(w, "peak_activation_memory", 0) or 0),
            **memory()
        )
    data["guard"] = bool(getattr(r.cudagraph_manager, "pad_guard_installed", False))
    assert data["guard"] == (mode == "guard")
    return engine, data


def memory():
    import torch

    st = torch.cuda.memory_stats()
    return dict(
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        active=st.get("active_bytes.all.current"),
        inactive_split=st.get("inactive_split_bytes.all.current"),
        peak=torch.cuda.max_memory_allocated(),
        oom=st.get("num_ooms"),
        retries=st.get("num_alloc_retries"),
    )


def add(engine, name, tokens, n):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.renderers.inputs.preprocess import parse_model_prompt

    msg = parse_model_prompt(
        engine.vllm_config.model_config, dict(prompt_token_ids=list(tokens))
    )
    (p,) = engine.renderer.render_cmpl([msg], engine.renderer.default_cmpl_tok_params)
    return engine.add_request(
        name,
        p,
        SamplingParams(
            temperature=0,
            ignore_eos=True,
            detokenize=False,
            max_tokens=n,
            output_kind=RequestOutputKind.DELTA,
        ),
    )


def active(e):
    c = e.engine_core.engine_core
    return (
        e.has_unfinished_requests()
        or c.scheduler.has_requests()
        or c.batch_queue
        or c.deferred_step
    )
