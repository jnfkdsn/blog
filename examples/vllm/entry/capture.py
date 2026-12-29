"""Run one experiment per process. See README before using a GPU."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import probe

HERE = Path(__file__).resolve().parent
PROMPTS = json.loads((HERE / "prompts.json").read_text())
MODES = [
    "single",
    "budget",
    "rows",
    "local-sync",
    "mp-sync",
    "local-auto",
    "mp-auto",
    "stream",
    "practice",
    "context",
]


def render(engine, name):
    from vllm.renderers.inputs.preprocess import parse_model_prompt

    parsed = parse_model_prompt(
        engine.vllm_config.model_config, dict(prompt_token_ids=PROMPTS[name])
    )
    (msg,) = engine.renderer.render_cmpl(
        [parsed], engine.renderer.default_cmpl_tok_params
    )
    return msg


def offline(mode, args, log):
    from vllm import LLMEngine, EngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    single = mode in ("single", "budget")
    if single:
        probe.startup(log)
    engine = LLMEngine.from_engine_args(EngineArgs(**args))
    cli = engine.engine_core
    try:
        cfg = engine.vllm_config
        log(
            "client",
            client=type(cli).__name__,
            effective_async=cfg.scheduler_config.async_scheduling,
            model_type=cfg.model_config.hf_config.model_type,
            context=cfg.model_config.max_model_len,
            block=cfg.cache_config.block_size,
            eager=cfg.model_config.enforce_eager,
        )
        if not mode.startswith("mp-"):
            probe.watch(
                cli.engine_core,
                log if single else probe.Record("core"),
                single or mode == "rows",
            )
        if mode == "single":
            probe.weight_check(
                cli.engine_core.model_executor.driver_worker.model_runner,
                Path(args["model"]),
                log,
            )
        if mode == "budget":
            return
        add, receive = cli.add_request, cli.get_output

        def sending(req):
            log("send", **probe.packet(req))
            return add(req)

        def receiving():
            packet = receive()
            log("packet", items=probe.items(packet.outputs))
            return packet

        cli.add_request, cli.get_output = sending, receiving

        def request(key, count, source=None, **kw):
            params = SamplingParams(
                temperature=kw.pop("temperature", 0),
                max_tokens=count,
                ignore_eos=True,
                **kw
            )
            handle = engine.add_request(key, render(engine, source or key), params)
            log("handle", key=key, internal=handle)

        def step():
            outputs = engine.step()
            log("delivered", outputs=[probe.delivery(o) for o in outputs])
            return outputs

        def drain():
            while engine.has_unfinished_requests():
                step()

        request("A", 2)
        if single:
            drain()
            request(
                "pair",
                2,
                "C",
                n=2,
                seed=17,
                temperature=0.7,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            drain()
        else:
            request("B", 1)
            while engine.has_unfinished_requests():
                if any(o.request_id == "B" and o.finished for o in step()):
                    break
            else:
                raise RuntimeError("B did not finish")
            request("C", 1)
            drain()
            request("D", 1)
            drain()
    finally:
        cli.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, default=HERE.parent / "runs")
    parser.add_argument(
        "--prompts", type=Path, help="override A/B/C/D token lists for offline modes"
    )
    opt = parser.parse_args()
    if opt.prompts:
        if opt.mode in ("stream", "practice", "context", "budget"):
            parser.error("override is available for offline generation only")
        replacement = json.loads(opt.prompts.read_text())
        if set(replacement) != set(PROMPTS) or not all(
            isinstance(p, list)
            and 0 < len(p) <= 190
            and all(type(x) is int and 0 <= x < 151936 for x in p)
            for p in replacement.values()
        ):
            parser.error("use four nonempty lists of up to 190 Qwen3 token IDs")
        PROMPTS.update(replacement)
    model = opt.model.resolve(strict=True)
    root = opt.out.resolve() / opt.mode
    root.mkdir(parents=True, exist_ok=False)
    online = opt.mode in ("stream", "practice", "context")
    mp = opt.mode.startswith("mp-") or online
    os.environ.update(
        TRACE_RUN=str(root),
        VLLM_ENABLE_V1_MULTIPROCESSING=str(int(mp)),
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
    )
    import vllm

    if vllm.__version__ != "0.36.0":
        raise RuntimeError("This probe is for vLLM 0.36.0")
    args = dict(
        max_model_len=18 if opt.mode == "context" else 192,
        max_num_batched_tokens=192,
        max_num_seqs=4,
        block_size=16,
        seed=17,
        dtype="bfloat16",
        gpu_memory_utilization=0.60,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=True,
        disable_log_stats=True,
    )
    if opt.mode != "budget":
        args["kv_cache_memory_bytes"] = 96 * 1024**2
    if opt.mode in ("single", "budget", "rows") or opt.mode.endswith("-sync"):
        args["async_scheduling"] = False
    log = probe.Record("front")
    log("options", mode=opt.mode, version=vllm.__version__, args=args)
    args["model"] = str(model)
    if online:
        from streaming import serve

        cases = None
        if opt.mode == "context":
            cases = []  # No completion streams, only the standard chat request.
        if opt.mode == "practice":
            cases = json.loads((HERE / "practice.json").read_text())
        asyncio.run(serve(args, log, PROMPTS, render, cases))
    else:
        offline(opt.mode, args, log)
    log("done")


if __name__ == "__mp_main__" and os.environ.get("TRACE_RUN"):
    probe.spawned()
if __name__ == "__main__":
    main()
