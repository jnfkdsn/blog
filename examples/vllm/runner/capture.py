"""Collect one named experiment on local Qwen3-1.7B. Observation synchronizes."""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

modes = (
    "chunk",
    "pressure",
    "together",
    "flashinfer",
    "layer",
    "neighbors",
    "scores",
    "raw",
    "processed",
    "exercise",
)


def scenarios(engine, trace, mode):
    from vllm import SamplingParams
    from vllm.renderers.inputs.preprocess import parse_model_prompt

    def add(name, ids, count=1, **opts):
        prompt = dict(prompt_token_ids=list(ids))
        parsed = parse_model_prompt(engine.vllm_config.model_config, prompt)
        (msg,) = engine.renderer.render_cmpl(
            [parsed], engine.renderer.default_cmpl_tok_params
        )
        args = dict(
            temperature=0,
            max_tokens=count,
            ignore_eos=True,
            detokenize=False,
            skip_reading_prefix_cache=True,
        )
        args.update(opts)
        params = SamplingParams(**args)
        uid = engine.add_request(name, msg, params)
        trace.add(name, uid, prompt, count, 0, args, params)

    def step():
        if trace.turn > 80:
            raise RuntimeError("Check progress")
        trace.deliver(engine.step())

    def drain():
        while engine.has_unfinished_requests():
            step()

    prompts = json.loads((HERE.parent / "entry/prompts.json").read_text())
    a, b = prompts["A"], prompts["B"]
    if mode == "layer":
        add("B", b, 2)
    elif mode in ("raw", "processed"):
        p = dict(temperature=0.8, top_k=5, top_p=0.9, seed=42, logprobs=3)
        add("B", b, 3, **p)
        add("Long", range(500, 555), 2, logprobs=2)
        step()
        add("C", prompts["C"], 1, logprobs=2)
        drain()
        add("Repeat", b, 3, **p)
        drain()
        add("Other", b, 3, **{**p, "seed": 123})
        drain()
        add("Stop", b, 5, stop_token_ids=[12095, 26081], logprobs=2)
    elif mode == "neighbors":
        for tag, neighbors in [
            ("solo", []),
            ("n15", [a[:15]]),
            ("n16", [a]),
            ("changed", [list(range(600, 616))]),
            ("split", [a[:7], a[7:]]),
            ("equal", [b[::-1]]),
            ("first", [b[::-1]]),
            ("again", [a[:15]]),
            ("common15", [a[:15]]),
            ("common16", [a]),
            ("common63", [list(range(600, 663))]),
            ("bias15", [a[:15]]),
            ("bias16", [a]),
            *(
                (f"long{n}", [list(range(600, 600 + n))])
                for n in (31, 47, 48, 63, 79, 111, 112, 127)
            ),
        ]:
            force = dict(allowed_token_ids=[12095]) if tag.startswith("common") else {}
            if tag.startswith("bias"):
                force = dict(logit_bias={26081: 0.0625})
            if tag == "first":
                add(tag, b, 2)
            for i, ids in enumerate(neighbors):
                add(f"A{i}_{tag}", ids)
            if tag != "first":
                add(tag, b, 2, **force)
            drain()
    elif mode == "exercise":
        for q in json.loads((HERE / "exercise.json").read_text()):
            while trace.turn < q["after"]:
                step()
            add(
                q["name"],
                range(q["start"], q["start"] + q["length"]),
                q["outputs"],
                skip_reading_prefix_cache=False,
            )
    drain()
    trace.end()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=modes)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/runner"))
    args = parser.parse_args()
    path = args.model.resolve(strict=True)
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
        HF_HUB_OFFLINE="1",
    )
    import vllm

    if vllm.__version__ != "0.36.0":
        raise RuntimeError("Use vLLM 0.36.0")
    # The chapter 5–9 driver uses a module-local import.
    sys.path.insert(0, str(HERE.parent / "schedule"))
    from schedule.capture import configure, run
    from tracing import RunnerTrace

    mode = args.mode
    case = "together" if mode == "flashinfer" else mode
    opts = configure("chunk" if mode in ("raw", "processed") else case)
    if mode == "flashinfer":
        opts["attention_config"] = {"backend": "FLASHINFER"}
    if mode in ("raw", "processed"):
        opts["logprobs_mode"] = mode + "_logprobs"
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / (mode + ".txt")).open("x", encoding="utf8") as f:
        engine = vllm.LLMEngine.from_engine_args(
            vllm.EngineArgs(model=str(path), **opts)
        )
        try:
            t = RunnerTrace(engine, f, mode, opts)
            if mode == "layer":
                from layer import Reference

                Reference(t, path)
            if mode in ("neighbors", "scores"):
                from compare import Compare

                Compare(t, mode)
            if case == "together":
                from backend import inspect_backend

                with inspect_backend(t):
                    run(engine, case, t, 4, None)
            elif case in ("chunk", "pressure", "scores"):
                run(engine, case, t, 4, None)
            else:
                scenarios(engine, t, mode)
        finally:
            engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
