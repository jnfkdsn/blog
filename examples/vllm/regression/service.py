"""Loopback HTTP/SSE. Use a fresh process for each run. Do not expose this lab."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import time
from engine import BASE, PROMPTS, configure


def trace_core():
    # Installed in the separately spawned engine process for the audit only.
    from vllm.v1.engine.core import EngineCoreProc
    import torch

    original = EngineCoreProc.run_busy_loop

    def loop(c):
        s = c.scheduler
        r = c.model_executor.driver_worker.model_runner
        pool = s.kv_cache_manager.block_pool
        path = Path(os.environ["REGRESSION_TRACE"])
        count = 0
        with path.open("x") as fp:

            def log(k, **kw):
                print(json.dumps(dict(event=k, **kw)), file=fp, flush=True)

            log(
                "init",
                scheduler=type(s).__name__,
                capacity=pool.num_gpu_blocks,
                guard=bool(getattr(r.cudagraph_manager, "pad_guard_installed", False)),
            )
            abort = c.abort_requests

            def cancel(ids, *a, **kw):
                before = list(s.requests)
                result = abort(ids, *a, **kw)
                log("abort", ids=list(ids), before=before, after=list(s.requests))
                return result

            c.abort_requests = cancel
            replay = torch.cuda.CUDAGraph.replay

            def launch(graph):
                nonlocal count
                count += 1
                return replay(graph)

            torch.cuda.CUDAGraph.replay = launch
            execute = c.model_executor.execute_model
            prepare = r.prepare_inputs
            desc = []

            def note(d, state, b, *a, **kw):
                desc[:] = [b.cg_mode.name, b.num_tokens]
                return prepare(d, state, b, *a, **kw)

            r.prepare_inputs = note

            def submit(d, *a, **kw):
                nonlocal count
                count = 0
                desc.clear()
                result = execute(d, *a, **kw)
                log(
                    "execute",
                    counts=d.num_scheduled_tokens,
                    path=desc,
                    replays=count,
                    retired=sorted(d.finished_req_ids),
                )
                return result

            c.model_executor.execute_model = submit
            confirm = s.update_from_output

            def commit(d, raw, *a, **kw):
                result = confirm(d, raw, *a, **kw)
                log(
                    "confirm",
                    ids=list(d.num_scheduled_tokens),
                    sent={
                        o.request_id: list(o.new_token_ids)
                        for item in result.values()
                        for o in item.outputs
                    },
                    free=pool.get_num_free_blocks(),
                    active=list(s.requests),
                )
                return result

            s.update_from_output = commit
            return original(c)

    EngineCoreProc.run_busy_loop = loop


def plan():
    # Fixed intended arrival times. Each wave uses a fresh prefix.
    for i in range(8):
        first = 2000 + i
        start = 400 * i
        short = [first] + PROMPTS["A"] + PROMPTS["A"]
        for kind, delay, tokens, n in [
            ("target", 0, short, 8),
            ("long", 8, [4000 + i] + PROMPTS["B"] * 9, 8),
            ("near", 12, [5000 + i] + PROMPTS["A"] + PROMPTS["B"], 6),
            ("shared", 36, short[:-1] + [11 + i + 1], 6),
        ]:
            yield dict(case=f"{kind}-{i}", kind=kind, at=start + delay, ids=tokens, n=n)


async def trials(client, engine, audit, custom):
    report = []
    cli = engine.engine_core
    sent = []
    abort = asyncio.Event()
    resets = {}

    async def cold(when):
        resets[when] = await engine.reset_prefix_cache()
        if resets[when] is not True:
            raise RuntimeError(f"prefix cache reset failed {when}")

    if audit:
        stop = cli.abort_requests_async

        async def record(keys):
            result = await stop(keys)
            if keys:
                sent.append(list(keys))
                abort.set()
            return result

        cli.abort_requests_async = record

    async def send(case, kind, at, ids, n, close=False, request=None):
        target = epoch + at * 1_000_000
        await asyncio.sleep(max(0, (target - time.perf_counter_ns()) / 1e9))
        t = time.perf_counter_ns()
        row = dict(
            case=case,
            kind=kind,
            intent_ms=at,
            delay_ns=t - target,
            n=n,
            frames=[],
            status="unfinished",
            http=None,
        )
        body = dict(
            model="local",
            prompt=ids,
            max_tokens=n,
            temperature=0,
            stream=True,
            ignore_eos=True,
            return_token_ids=True,
            stream_options={"include_usage": True},
        )
        try:
            async with asyncio.timeout(20):
                async with client.stream(
                    "POST",
                    "completions",
                    json=body,
                    headers={"X-Request-Id": request or case},
                ) as response:
                    row["http"] = response.status_code
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        elapsed = time.perf_counter_ns() - t
                        if line[5:].strip() == "[DONE]":
                            row.update(status="done", done_ns=elapsed)
                            break
                        item = json.loads(line[5:])
                        row["external"] = item.get("id")
                        if item.get("usage"):
                            u = item["usage"]
                            row["usage"] = [
                                u["prompt_tokens"],
                                u["completion_tokens"],
                                (u.get("prompt_tokens_details") or {}).get(
                                    "cached_tokens"
                                ),
                            ]
                        for choice in item.get("choices", []):
                            text = choice.get("text") or ""
                            row["frames"].append(
                                [
                                    elapsed,
                                    choice.get("token_ids") or [],
                                    text,
                                    choice.get("finish_reason"),
                                ]
                            )
                        if close and any(f[2] for f in row["frames"]):
                            row.update(status="closed", closed_ns=elapsed)
                            break
        except TimeoutError:
            row["status"] = "timeout"
        except Exception as exc:
            row.update(status="failed", error=type(exc).__name__)
        return row

    epoch = time.perf_counter_ns()
    one = PROMPTS["A"] + PROMPTS["B"]
    for i in range(2):
        r = await send(f"warm{i}", "warm", 0, one, 4)
        assert r["status"] == "done", r
    await cold("after_warmup")
    if audit:
        epoch = time.perf_counter_ns()
        report.append(await send("cut", "cut", 0, one, 128, True, "repeat"))
        await asyncio.wait_for(abort.wait(), timeout=10)
        retry = list(range(900, 933))
        report.append(await send("retry", "retry", 0, retry, 4, request="repeat"))
        await cold("before_reference")
        report.append(await send("reference", "reference", 0, retry, 4))
        await asyncio.sleep(0.2)
    else:
        epoch = time.perf_counter_ns() + 20_000_000
        report = await asyncio.gather(*(send(**row) for row in custom))
    return dict(requests=report, aborts=sent, resets=resets)


async def serve(conf, a, out):
    import httpx, uvicorn
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.entrypoints.launchers.app import build_app
    from vllm.entrypoints.launchers.api_server.app_state import init_app_state
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    e = AsyncLLM.from_engine_args(AsyncEngineArgs(served_model_name=["local"], **conf))
    try:
        flags = make_arg_parser(FlexibleArgumentParser()).parse_args(
            [
                "--model",
                conf["model"],
                "--served-model-name",
                "local",
                "--disable-log-stats",
                "--enable-prompt-tokens-details",
            ]
        )
        tasks = await e.get_supported_tasks()
        app = build_app(flags, tasks, e.model_config)
        await init_app_state(e, app.state, flags, tasks)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host="127.0.0.1",
                    log_level="warning",
                    access_log=False,
                    http="h11",
                )
            )
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Server did not start")
                    await asyncio.sleep(0.01)
                url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1/"
                workload = json.loads(a.plan.read_text()) if a.plan else list(plan())
                async with httpx.AsyncClient(
                    base_url=url, trust_env=False, timeout=20
                ) as client:
                    result = await trials(client, e, a.task == "audit", workload)
                result.update(
                    mode=a.mode,
                    task=a.task,
                    async_scheduling=e.vllm_config.scheduler_config.async_scheduling,
                )
                if a.task in ("stream", "routes"):
                    result["plan"] = workload
                (out / "run.json").write_text(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                print("client", [(x["case"], x["status"]) for x in result["requests"]])
            finally:
                server.should_exit = True
                await task
    finally:
        e.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("audit", "stream", "routes"))
    p.add_argument("mode", choices=("ag", "guard"))
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE / "runs/regression")
    p.add_argument(
        "--plan", type=Path, help="Local synthetic arrivals, stream and routes only"
    )
    a = p.parse_args()
    root = a.root.resolve()
    out = root / (a.task + "-" + a.mode)
    out.mkdir(parents=True)
    if a.task in ("audit", "routes"):
        os.environ["REGRESSION_TRACE"] = str(out / "core.jsonl")
    else:
        os.environ.pop("REGRESSION_TRACE", None)
    conf = configure(a.model, a.mode, "fixed", root, online=True)
    asyncio.run(serve(conf, a, out))


if __name__ == "__mp_main__" and os.environ.get("REGRESSION_TRACE"):
    trace_core()
if __name__ == "__main__":
    main()
