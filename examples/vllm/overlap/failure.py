"""Controlled failure in one private engine. Do not load this into a running service."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parents[1]


def recorder(role):
    root = Path(os.environ["LOCAL_VLLM_FAULT_TRACE"])
    f = (root / f"{role}.txt").open("x", buffering=1)
    n = 0

    def log(event, **kw):
        nonlocal n
        print(json.dumps(dict(i=n, event=event, **kw), separators=(",", ":")), file=f)
        n += 1

    return log


def install():
    from vllm.v1.engine.core import EngineCoreProc

    run = EngineCoreProc.run_busy_loop

    def loop(core):
        log = recorder("core")
        log("start", pid=os.getpid(), executor=type(core.model_executor).__name__)
        receive = core.add_request
        worker = core.model_executor.driver_worker.worker
        execute = worker.execute_model
        send_dead = core._send_engine_dead
        close = core.shutdown
        steps = 0

        def arrive(req, *a, **kw):
            log("received", uid=req.request_id)
            return receive(req, *a, **kw)

        def faulty(plan, *a, **kw):
            nonlocal steps
            names = plan.num_scheduled_tokens
            pending = [d.num_scheduled_tokens for _, d, _ in core.batch_queue]
            log("execute", batch=names, pending=pending)
            if any(uid.startswith("fault") for uid in names):
                steps += 1
                if steps == 2:
                    # Bound the artificial delay and let both front tasks subscribe.
                    gate = Path(os.environ["LOCAL_VLLM_FAULT_TRACE"]) / "ready"
                    end = time.monotonic() + 5
                    while not gate.exists() and time.monotonic() < end:
                        time.sleep(0.005)
                    log("inject", gate=gate.exists(), worker=type(worker).__name__)
                    raise RuntimeError("intentional failure in local vLLM lab")
            return execute(plan, *a, **kw)

        def notify():
            log("notify")
            send_dead()
            log("notified", sender_alive=core.output_thread.is_alive())

        def shutdown(*a, **kw):
            log("shutdown")
            close(*a, **kw)
            log("closed")

        core.add_request, worker.execute_model = arrive, faulty
        core._send_engine_dead, core.shutdown = notify, shutdown
        return run(core)

    EngineCoreProc.run_busy_loop = loop


async def session(model, root):
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import BackgroundResources
    from vllm.v1.engine.exceptions import EngineDeadError
    from vllm.sampling_params import RequestOutputKind

    sys.path.insert(0, str(BASE / "entry"))
    from capture import render

    log = recorder("front")
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=str(model),
            max_model_len=192,
            max_num_batched_tokens=192,
            max_num_seqs=4,
            block_size=16,
            kv_cache_memory_bytes=32 * 1024**2,
            enforce_eager=True,
            dtype="bfloat16",
            seed=17,
            gpu_memory_utilization=0.52,
            enable_prefix_caching=True,
            async_scheduling=True,
            async_scheduling_depth=2,
            disable_log_stats=True,
        )
    )
    cli = engine.engine_core
    (proc,) = cli.resources.engine_manager.processes
    op = engine.output_processor
    check, fail = BackgroundResources.validate_alive, op.propagate_error
    send, abort = cli.add_request_async, cli.abort_requests_async
    log("start", pid=os.getpid(), child=proc.pid, client=type(cli).__name__)
    pending = asyncio.Event()
    subscribed = set()

    async def add(req):
        await send(req)
        name = req.external_req_id
        log("submitted", name=name, uid=req.request_id)
        if name == "short":
            pending.set()
        if name.startswith("fault"):
            subscribed.add(name)
            if len(subscribed) == 2:
                log("ready", waiting=list(op.request_states))
                (root / "ready").touch(exist_ok=False)

    async def cancel(ids):
        await abort(ids)
        log("abort", ids=list(ids), waiting=list(op.request_states))

    def validate(resources, frames):
        try:
            return check(resources, frames)
        except EngineDeadError:
            log("death_frame", dead=resources.engine_dead)
            raise

    def propagate(error):
        log("propagate", error=type(error).__name__, waiting=list(op.request_states))
        fail(error)

    async def request(name, n):
        p = SamplingParams(
            temperature=0,
            max_tokens=n,
            ignore_eos=True,
            output_kind=RequestOutputKind.DELTA,
        )
        log("begin", name=name, limit=n)
        try:
            async for out in engine.generate(render(engine, "A"), p, name):
                log(
                    "yield",
                    name=name,
                    ids=list(out.outputs[0].token_ids),
                    end=out.finished,
                )
        except EngineDeadError as err:
            log("error", name=name, error=type(err).__name__, alive=proc.is_alive())
            return type(err).__name__
        return "finished"

    cli.add_request_async, cli.abort_requests_async = add, cancel
    BackgroundResources.validate_alive, op.propagate_error = validate, propagate
    try:
        if root.name == "restart":
            assert await asyncio.wait_for(request("later", 1), 30) == "finished"
            return
        # Force a deadline while the generator is waiting for its first result.
        task = asyncio.create_task(request("short", 32))
        await asyncio.wait_for(pending.wait(), 20)
        for protect in (True, False):
            try:
                await asyncio.wait_for(
                    asyncio.shield(task) if protect else task, timeout=0
                )
            except TimeoutError:
                log(
                    "timeout",
                    protected=protect,
                    cancelled=task.cancelled(),
                    waiting=list(op.request_states),
                )
            else:
                raise RuntimeError("Request finished before timeout, repeat the run")
        assert await asyncio.wait_for(request("healthy", 2), 30) == "finished"
        results = await asyncio.wait_for(
            asyncio.gather(request("faultA", 8), request("faultB", 8)), 30
        )
        assert results == ["EngineDeadError"] * 2
        assert await asyncio.wait_for(request("later", 1), 5) == "EngineDeadError"
        log("settled", dead=cli.resources.engine_dead, waiting=list(op.request_states))
        await asyncio.to_thread(proc.join, 10)
        log("joined", alive=proc.is_alive(), exitcode=proc.exitcode)
    finally:
        engine.shutdown()
        await asyncio.sleep(0)
        BackgroundResources.validate_alive = check
        log("closed", waiting=list(op.request_states), alive=proc.is_alive())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, default=BASE / "runs/overlap")
    p.add_argument(
        "--restart",
        action="store_true",
        help="Use a fresh process, do not inject a failure, send only later",
    )
    args = p.parse_args()
    root = args.out.resolve() / ("restart" if args.restart else "failure")
    root.mkdir(exist_ok=False, parents=True)
    os.environ.update(
        LOCAL_VLLM_FAULT_TRACE=str(root),
        HF_HUB_OFFLINE="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
    )
    import vllm

    if vllm.__version__ != "0.36.0":
        p.error("Use vLLM 0.36.0")
    asyncio.run(session(args.model.resolve(strict=True), root))


if __name__ == "__mp_main__" and os.environ.get("LOCAL_VLLM_FAULT_TRACE"):
    if Path(os.environ["LOCAL_VLLM_FAULT_TRACE"]).name == "failure":
        install()
if __name__ == "__main__":
    main()
