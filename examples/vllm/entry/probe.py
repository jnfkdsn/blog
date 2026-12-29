"""Read vLLM 0.36.0 Python boundaries. Single GPU / UniProcExecutor only."""

import itertools
import json
import os
from pathlib import Path


class Record:
    """One local event index per process. Flush each record even on failed runs."""

    def __init__(self, role):
        self.path = Path(os.environ["TRACE_RUN"]) / (role + ".txt")
        self.fp = self.path.open("x", encoding="utf-8")
        self.indices = itertools.count()

    def __call__(self, event, **fields):
        line = dict(i=next(self.indices), pid=os.getpid(), event=event, **fields)
        print(json.dumps(line, ensure_ascii=False), file=self.fp, flush=True)


def items(outputs):
    return [
        [o.request_id, list(o.new_token_ids), str(o.finish_reason)] for o in outputs
    ]


def delivery(out):
    return dict(
        key=out.request_id,
        finished=out.finished,
        hit=out.num_cached_tokens,
        choices=[
            dict(
                index=c.index,
                ids=list(c.token_ids),
                text=c.text,
                reason=c.finish_reason,
                stop=c.stop_reason,
            )
            for c in out.outputs
        ],
    )


def packet(req):
    p = req.sampling_params
    return dict(
        key=req.external_req_id,
        uid=req.request_id,
        ids=list(req.prompt_token_ids),
        seed=p.seed,
        n=p.n,
        kind=p.output_kind.name,
        limit=p.max_tokens,
    )


def startup(log):
    # Keep this patch local to the process constructing this particular engine.
    from vllm.v1.worker.gpu_worker import Worker
    from vllm.v1.worker import extensible_kv_cache as ext

    measure = ext.measure_kv_cache_bytes
    within = ext.ExtensibleKVCache.blocks_within

    def measured(**kw):
        result = measure(**kw)
        log(
            "measured",
            **kw,
            allowed=result,
            floor=ext.KV_CACHE_MARGIN_FLOOR_BYTES,
            fraction=ext.KV_CACHE_MARGIN_FRACTION,
        )
        return result

    def blocks(cache, num_bytes):
        count = within(cache, num_bytes)
        log(
            "fit",
            budget=num_bytes,
            capacity=cache.capacity_blocks,
            granule=cache.buffer.granularity,
            strides=list(cache.segment_strides),
            count=count,
            physical=cache.physical_bytes_for(count),
        )
        return count

    ext.measure_kv_cache_bytes = measured
    ext.ExtensibleKVCache.blocks_within = blocks

    def after(name):
        original = getattr(Worker, name)

        def wrapper(w, *a, **kw):
            result = original(w, *a, **kw)
            info = {}
            if name == "init_device":
                info.update(
                    initial_free=w.init_snapshot.free_memory,
                    total=w.init_snapshot.total_memory,
                    requested=w.requested_memory,
                    runner=type(w.model_runner).__name__,
                )
            if name == "load_model":
                info.update(
                    weights=int(w.model_runner.model_memory_usage),
                    model=type(w.model_runner.model).__name__,
                )
                profile = w.model_runner.profile_run

                def run(*a, **kw):
                    y = profile(*a, **kw)
                    log("profile_run")
                    return y

                w.model_runner.profile_run = run
            if name == "determine_available_memory":
                info.update(
                    kv=result,
                    consumed=getattr(w, "total_consumed", None),
                    peak_extra=getattr(w, "peak_activation_memory", None),
                    graph=getattr(w, "cudagraph_memory_estimate", None),
                )
            log(name, **info)
            return result

        setattr(Worker, name, wrapper)

    for method in (
        "init_device",
        "load_model",
        "determine_available_memory",
        "initialize_from_config",
        "compile_or_warm_up_model",
    ):
        after(method)


def weight_check(runner, model_dir, log):
    """Inspect selected loaded tensors without distributing any model weights."""
    import torch
    from safetensors import safe_open

    files = json.loads((model_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    model = runner.model
    joint = model.model.layers[0].self_attn.qkv_proj.weight.detach().cpu()
    segments, offset = [], 0
    for name in ("q", "k", "v"):
        key = f"model.layers.0.self_attn.{name}_proj.weight"
        with safe_open(str(model_dir / files[key]), framework="pt") as source:
            tensor = source.get_tensor(key)
            end = offset + tensor.shape[0]
            segments.append(
                dict(
                    name=name,
                    shape=list(tensor.shape),
                    offset=offset,
                    equal=torch.equal(tensor, joint[offset:end]),
                )
            )
            offset = end
    embed, head = model.model.embed_tokens.weight, model.lm_head.weight
    log(
        "weights",
        shape=list(joint.shape),
        dtype=str(joint.dtype),
        segments=segments,
        tie_storage=head.data_ptr() == embed.data_ptr(),
        embedding=list(embed.shape),
        checkpoint_keys=[
            k for k in ("model.embed_tokens.weight", "lm_head.weight") if k in files
        ],
    )


def watch(core, log, read_device=False):
    """Correlate schedule with update, including empty decisions. No cross-process clock."""
    scheduler = core.scheduler
    executor = core.model_executor
    runner = executor.driver_worker.model_runner
    pool = scheduler.kv_cache_manager.block_pool

    def state():
        return dict(
            active=sorted(scheduler.requests),
            free=pool.get_num_free_blocks(),
            slots=dict(runner.req_states.req_id_to_index),
            queued=len(core.batch_queue or []),
        )

    log(
        "ready",
        executor=type(executor).__name__,
        scheduler=type(scheduler).__name__,
        step=core.step_fn.__name__,
        max_batches=core.batch_queue_size,
        blocks=pool.num_gpu_blocks,
        **state(),
    )
    accept, abort = core.add_request, core.abort_requests
    schedule, confirm = scheduler.schedule, scheduler.update_from_output
    run, submit = runner.execute_model, executor.execute_model
    numbers = itertools.count(1)
    pending = {}

    def accepting(req, *a, **kw):
        result = accept(req, *a, **kw)
        log("accepted", uid=req.request_id)
        return result

    def cancelling(request_ids, *a, **kw):
        before = state()
        result = abort(request_ids, *a, **kw)
        log("cancel", uids=list(request_ids), before=before, **state())
        return result

    def planning(*a, **kw):
        d = schedule(*a, **kw)
        seq = next(numbers)
        pending[id(d)] = seq
        pages = (
            {
                uid: scheduler.kv_cache_manager.get_block_ids(uid)
                for uid in d.num_scheduled_tokens
            }
            if read_device
            else None
        )
        log(
            "scheduled",
            seq=seq,
            counts=dict(d.num_scheduled_tokens),
            pages=pages,
            retired=sorted(d.finished_req_ids),
            **state(),
        )
        return d

    def executing(scheduler_output, *a, **kw):
        log("submit", seq=pending[id(scheduler_output)])
        return submit(scheduler_output, *a, **kw)

    def running(scheduler_output, *a, **kw):
        result = run(scheduler_output, *a, **kw)
        log(
            "runner_return",
            counts=dict(scheduler_output.num_scheduled_tokens),
            retired=sorted(scheduler_output.finished_req_ids),
            returned=type(result).__name__,
            **state(),
        )
        return result

    def confirming(scheduler_output, model_runner_output):
        result = confirm(scheduler_output, model_runner_output)
        log(
            "confirmed",
            seq=pending.pop(id(scheduler_output)),
            items=[x for p in result.values() for x in items(p.outputs)],
            **state(),
        )
        return result

    core.add_request, core.abort_requests = accepting, cancelling
    scheduler.schedule, scheduler.update_from_output = planning, confirming
    executor.execute_model, runner.execute_model = executing, running
    if read_device:
        prepare, sample = runner.prepare_inputs, executor.sample_tokens

        def inputs(*a, **kw):
            b = prepare(*a, **kw)
            n = b.num_tokens
            log(
                "batch",
                uids=list(b.req_ids),
                ids=b.input_ids[:n].tolist(),
                starts=b.query_start_loc_np[: b.num_reqs + 1].tolist(),
                slots=b.idx_mapping_np.tolist(),
                pos=b.positions[:n].tolist(),
                take=b.logits_indices.tolist(),
                lengths=b.seq_lens[: b.num_reqs].tolist(),
            )
            return b

        def sampling(*a, **kw):
            log("sample")
            return sample(*a, **kw)

        runner.prepare_inputs, executor.sample_tokens = inputs, sampling


def spawned():
    from vllm.v1.engine.core import EngineCoreProc

    main = EngineCoreProc.run_busy_loop

    def loop(core):
        log = Record("core")
        watch(core, log)
        return main(core)

    EngineCoreProc.run_busy_loop = loop
