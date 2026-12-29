"""Async generator, slow consumer, stop strings, and real loopback HTTP/SSE."""

import asyncio
import json
import socket

import probe


async def http_cases(engine, log, prompts, sent_abort, model, cases=None):
    import httpx
    import uvicorn
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.entrypoints.launchers.app import build_app
    from vllm.entrypoints.launchers.api_server.app_state import init_app_state
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", model, "--served-model-name", "local", "--disable-log-stats"]
    )
    tasks = await engine.get_supported_tasks()
    app = build_app(args, tasks, engine.model_config)
    await init_app_state(engine, app.state, args, tasks)

    async def observed(scope, receive, send):
        if scope["type"] != "http":
            return await app(scope, receive, send)
        tag = dict(scope["headers"]).get(b"x-case", b"other").decode()
        log(
            "http_open",
            case=tag,
            path=scope["path"],
            spec=scope["asgi"]["spec_version"],
        )

        async def incoming():
            msg = await receive()
            if msg["type"] == "http.disconnect":
                log("http_disconnect", case=tag)
            return msg

        async def outgoing(msg):
            await send(msg)
            if msg["type"] == "http.response.body":
                log(
                    "asgi_write",
                    case=tag,
                    size=len(msg.get("body", b"")),
                    more=msg.get("more_body", False),
                )

        try:
            await app(scope, incoming, outgoing)
        finally:
            log("http_exit", case=tag)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(
                observed,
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
                    raise RuntimeError("server did not start")
                await asyncio.sleep(0.01)
            url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1/"
            async with httpx.AsyncClient(
                base_url=url, timeout=60, trust_env=False
            ) as client:
                steps = (
                    cases
                    if cases is not None
                    else [
                        dict(prompt=prompts["A"], max_tokens=128, close_after=1),
                        dict(prompt=prompts["C"], max_tokens=3),
                    ]
                )
                for index, step in enumerate(steps):
                    tag = str(index) if cases is not None else ("cut", "retry")[index]
                    sent_abort.clear()
                    visible = 0
                    closed_early = False
                    body = dict(
                        prompt=step["prompt"],
                        model="local",
                        temperature=0,
                        stream=True,
                        ignore_eos=True,
                        max_tokens=step["max_tokens"],
                    )
                    if "stop" in step:
                        body["stop"] = step["stop"]
                    headers = {"X-Request-Id": "example", "X-Case": tag}
                    log("begin", case=tag)
                    async with client.stream(
                        "POST", "completions", json=body, headers=headers
                    ) as resp:
                        if resp.status_code != 200:
                            raise RuntimeError(await resp.aread())
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                log("http_done", case=tag)
                                break
                            event = json.loads(data)
                            choice = event["choices"][0]
                            log(
                                "sse",
                                case=tag,
                                key=event["id"],
                                text=choice["text"],
                                reason=choice["finish_reason"],
                            )
                            if choice["text"]:
                                visible += 1
                            if visible == step.get("close_after"):
                                closed_early = True
                                log("break_stream", case=tag)
                                break
                    log("client_closed", case=tag)
                    if closed_early:
                        await asyncio.wait_for(sent_abort.wait(), timeout=15)
                if cases:
                    return
                # Use the official chat route, default template and explicit thinking option.
                chat = dict(
                    model="local",
                    messages=[dict(role="user", content="Name a color.")],
                    chat_template_kwargs={"enable_thinking": False},
                    temperature=0,
                    max_tokens=3,
                )
                log("begin", case="chat", body=chat)
                reply = await client.post(
                    "chat/completions",
                    json=chat,
                    headers={"X-Case": "chat", "X-Request-Id": "template"},
                )
                if reply.status_code != 200:
                    raise RuntimeError(reply.text)
                result = reply.json()
                log(
                    "chat_reply",
                    key=result["id"],
                    text=result["choices"][0]["message"]["content"],
                    usage=result["usage"]["prompt_tokens"],
                )
        finally:
            server.should_exit = True
            await task


async def serve(args, log, prompts, render, cases=None):
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.sampling_params import RequestOutputKind

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(served_model_name=["local"], **args)
    )
    cli = engine.engine_core
    log(
        "client",
        client=type(cli).__name__,
        effective_async=engine.vllm_config.scheduler_config.async_scheduling,
    )
    sent_abort = asyncio.Event()
    send, abort = cli.add_request_async, cli.abort_requests_async
    process = engine.output_processor.process_outputs

    def got(outputs, *a, **kw):
        log("received", items=probe.items(outputs))
        return process(outputs, *a, **kw)

    async def sending(req):
        log("send", **probe.packet(req))
        return await send(req)

    async def cancelling(keys):
        log("sending_abort", uids=list(keys))
        result = await abort(keys)
        log("abort_return", uids=list(keys))
        if keys:
            sent_abort.set()
        return result

    cli.add_request_async, cli.abort_requests_async = sending, cancelling
    engine.output_processor.process_outputs = got
    try:
        if cases is not None:
            await http_cases(engine, log, prompts, sent_abort, args["model"], cases)
            return
        for case, source, count, kind in [
            ("cancel", "A", 64, "DELTA"),
            ("reopen", "C", 3, "DELTA"),
            ("prefix", "C", 3, "CUMULATIVE"),
            ("slow", "C", 4, "DELTA"),
            ("stop", "A", 16, "DELTA"),
        ]:
            stop = ["day,"] if case == "stop" else []
            log("begin", case=case, stop=stop)
            params = SamplingParams(
                temperature=0,
                max_tokens=count,
                ignore_eos=True,
                output_kind=RequestOutputKind[kind],
                stop=stop,
            )
            gen = engine.generate(render(engine, source), params, "same")
            try:
                async for output in gen:
                    log("yield", case=case, **probe.delivery(output))
                    if case == "cancel":
                        break
                    if case == "slow" and not output.finished:
                        await asyncio.sleep(0.4)
            finally:
                await gen.aclose()
            log("closed", case=case, subscribed=engine.get_num_unfinished_requests())
        await http_cases(engine, log, prompts, sent_abort, args["model"])
    finally:
        engine.shutdown()
