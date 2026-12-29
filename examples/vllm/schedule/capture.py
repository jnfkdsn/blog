"""One local, synchronous Qwen3 run. See the course README before launching."""

import argparse
import json
import os
from pathlib import Path

from observe import Trace

MODES = (
    "chunk",
    "wide",
    "share",
    "together",
    "scores",
    "window",
    "fifo",
    "protect",
    "arrival",
    "pressure",
    "cold",
    "extra",
    "margin",
    "loose",
    "strict",
    "equal",
    "late",
    "sweep",
    "investigate",
)


def configure(mode):
    args = dict(
        max_model_len=192,
        max_num_batched_tokens=192,
        max_num_seqs=4,
        block_size=16,
        kv_cache_memory_bytes=32 * 1024**2,
        dtype="bfloat16",
        seed=17,
        gpu_memory_utilization=0.52,
        enable_prefix_caching=mode not in ("cold", "strict", "loose"),
        disable_log_stats=True,
        enforce_eager=True,
        enable_chunked_prefill=True,
        async_scheduling=False,
        scheduler_reserve_full_isl=mode != "loose",
    )
    if mode in ("chunk", "wide"):
        args["max_num_batched_tokens"] = 32 if mode == "chunk" else 64
    if mode in ("window", "fifo", "protect", "arrival"):
        args.update(
            max_num_seqs=1,
            cache_aware_admission_window=2 if mode in ("window", "protect") else 0,
            cache_aware_admission_threshold=0.0,
        )
    if mode in ("scores", "strict", "loose"):
        args.update(max_num_batched_tokens=64)
    if mode in ("sweep", "equal", "investigate"):
        args.update(scheduling_policy="priority")
    if mode == "extra":
        args.update(kv_cache_memory_bytes=34 * 1024**2)
    if mode == "margin":
        args.update(watermark=0.12)
    return args


def run(engine, mode, trace, size, exercise):
    from vllm import SamplingParams
    from vllm.renderers.inputs.preprocess import parse_model_prompt

    def add(name, tokens, count=1, priority=0, salt=None, **opts):
        prompt = dict(prompt_token_ids=list(tokens))
        if salt is not None:
            prompt["cache_salt"] = salt
        parsed = parse_model_prompt(engine.vllm_config.model_config, prompt)
        (msg,) = engine.renderer.render_cmpl(
            [parsed], engine.renderer.default_cmpl_tok_params
        )
        params = SamplingParams(
            temperature=0, ignore_eos=True, max_tokens=count, detokenize=False, **opts
        )
        uid = engine.add_request(name, msg, params, priority=priority)
        trace.add(name, uid, prompt, count, priority, opts, params)

    def step():
        if trace.turn >= 64:
            raise RuntimeError("Inspect the prefix of the trace for stalled progress")
        trace.deliver(engine.step())

    def drain():
        while engine.has_unfinished_requests():
            step()

    if mode in ("chunk", "wide"):
        add("A", range(300, 317), 4)
        add("B", range(500, 555), 2)
        step()
        add("C", range(700, 709))
    elif mode in ("share", "together"):
        base = list(range(800, 833))
        add("X", base, 3)
        if mode == "share":
            step()
        add("Y", base[:32] + [1001, 1002, 1003])
        drain()
        if mode == "together":
            trace.end()
            return
        for key, ids, salt in [
            ("Z", base, None),
            ("Exact", base[:32], None),
            ("Changed", [1111] + base[1:], None),
            ("Isolated", base, "blue"),
            ("Again", base, "blue"),
        ]:
            add(key, ids, salt=salt)
            drain()
    elif mode in ("protect", "arrival"):
        base = list(range(800, 961))
        add("Seed", base)
        drain()
        add("Cold", range(1200, 1360))
        add("Warm", base)
    elif mode in ("scores", "window", "fifo"):
        base = list(range(800, 929))
        add("Seed", base)
        drain()
        if mode == "scores":
            add("Reference", base, prompt_logprobs=1)
            drain()
        for k in ("Plain", "Default", "From63", "From64"):
            opts = (
                {}
                if k == "Plain"
                else dict(
                    prompt_logprobs=1, prompt_logprob_start=64 if k == "From64" else 63
                )
            )
            if k.startswith("From"):
                opts.update(skip_reading_prefix_cache=False)
            if mode != "scores":
                add("U" + k, base[:113])
            add("V" + k, base, **opts)
            drain()
    elif mode == "investigate":
        for row in json.loads(exercise.read_text()):
            while trace.turn < row["after"]:
                if not engine.has_unfinished_requests():
                    raise ValueError("arrival after engine drained")
                step()
            add(
                row["name"],
                range(row["first"], row["first"] + row["length"]),
                row["outputs"],
                priority=row["priority"],
            )
    else:
        add("P", range(300, 428), 8 if mode in ("strict", "loose") else 4)
        add("Q", range(500, 660 if mode in ("strict", "loose") else 628), 4)
        if mode in ("late", "sweep", "equal"):
            for _ in range(3):
                step()
            add(
                "R",
                range(1100, 1100 + 16 * size),
                priority=-1 if mode == "sweep" else 0,
            )
    drain()
    trace.end()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/schedule"))
    parser.add_argument(
        "--pages", type=int, choices=range(1, 9), help="R size in sweep mode"
    )
    parser.add_argument(
        "--exercise", type=Path, default=Path(__file__).with_name("exercise.json")
    )
    args = parser.parse_args()
    if args.pages and args.mode != "sweep":
        parser.error("--pages only applies to sweep")
    model = args.model.resolve(strict=True)
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
        HF_HUB_OFFLINE="1",
    )
    import vllm

    if vllm.__version__ != "0.36.0":
        raise RuntimeError("Use the vLLM 0.36.0 environment")
    opts = configure(args.mode)
    pages = args.pages or 4
    tag = "sweep" + str(pages) if args.mode == "sweep" else args.mode
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / (tag + ".txt")).open("x", encoding="utf-8") as fp:
        engine = vllm.LLMEngine.from_engine_args(
            vllm.EngineArgs(model=str(model), **opts)
        )
        try:
            trace = Trace(engine, fp, tag, opts)
            run(engine, args.mode, trace, pages, args.exercise)
        finally:
            engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
