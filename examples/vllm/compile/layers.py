"""Compare the same valid rows at attention boundaries under two replay sizes."""
import argparse
import json
from pathlib import Path

from run import BASE, add, environment, options


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["cold", "wide"])
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE / "runs/compile")
    a = p.parse_args()
    base = a.root.resolve()
    assert (base / a.case / "run.json").is_file()
    environment(base / "cache" / a.case)
    import torch
    from vllm import EngineArgs, LLMEngine
    from vllm.compilation.counter import compilation_counter as cc

    inputs = json.loads((BASE / "entry/prompts.json").read_text())
    engine = LLMEngine.from_engine_args(EngineArgs(**options(a.model.resolve(), a.case)))
    out = base / ("layers-" + a.case)
    try:
        out.mkdir(exist_ok=False)
        assert cc.num_aot_artifacts_loaded == 1
        runner = engine.engine_core.engine_core.model_executor.driver_worker.model_runner
        config = json.loads((base / a.case / "run.json").read_text())
        first = config["steps"][0]
        t = first["desc"][1]
        assert first["desc"][0] == "PIECEWISE" and t == (64 if a.case == "cold" else 128)

        def compare(name, x):
            path = name + ".bf16"
            if trial == "native":
                x.contiguous().view(torch.int16).cpu().numpy().tofile(out / path)
            if a.case == "cold":
                return
            ref = base / "layers-cold" / path
            assert ref.stat().st_size == 2 * x.numel()
            src = torch.from_file(str(ref), dtype=torch.bfloat16, size=x.numel()).view_as(x).cuda()
            if (name == "hidden" and trial == "both_hidden") or (
                    name.startswith("o") and (trial == "all_attention"
                    or trial == "first_attention" and name == "o0")):
                x.copy_(src)
            if trial == "native":
                delta = (x.float() - src.float()).abs()
                assert torch.isfinite(delta).all()
                rows[name] = [int(delta.count_nonzero()), delta.max().item(),
                              int(delta[1 if name in ("hidden", "z") else 16:].count_nonzero())]

        def install(i, impl):
            forward = impl.forward

            def observe(layer, q, k, v, *args, **kwargs):
                assert i == len(seen) and len(q) == t
                seen.append(i)
                for name, x in zip("qkv", (q, k, v)):
                    compare(f"{name}{i}", x[:33])
                result = forward(layer, q, k, v, *args, **kwargs)
                compare(f"o{i}", kwargs["output"][:33])
                return result

            impl.forward = observe

        for i, layer in enumerate(runner.get_model().model.layers):
            install(i, layer.self_attn.attn.impl)

        logits = runner.model_state.compute_sample_logits

        def head(x):
            if x.shape[0] == 1:
                return logits(x)
            assert x.shape == (2, 2048)
            compare("hidden", x)
            z = logits(x)
            compare("z", z)
            scores[trial] = [z.argmax(-1).tolist(), z[1, [12095, 26081]].tolist()]
            return z

        runner.model_state.compute_sample_logits = head
        rows, scores = {}, {}
        trials = ["native"]
        if a.case == "wide":
            trials += ["first_attention", "all_attention", "both_hidden", "restore"]
        for trial in trials:
            assert engine.reset_prefix_cache()
            seen = []
            add(engine, "A", inputs["A"], 2)
            add(engine, "B", inputs["B"])
            first_batch = engine.step()
            assert len(seen) == 28 and all(r.num_cached_tokens == 0 for r in first_batch)
            assert engine.step()[0].finished  # full decode, no host attention calls
            assert len(seen) == 28
        assert (out / "z.bf16").read_bytes() == (base / a.case / "pair0.bf16").read_bytes()
        if a.case == "wide":
            assert scores["restore"] == scores["native"]
        report = dict(t=t, scores=scores, differences=rows)
        (out / "compare.json").write_text(json.dumps(report, indent=2) + "\n")
        print(t, scores, list(rows.items())[:4])
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
