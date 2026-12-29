"""Optional. Use the tests in a trusted local vLLM v0.36.0 source distribution."""
from pathlib import Path
import argparse
import json
import os
import runpy
import sys
from types import SimpleNamespace

from run import BASE, environment


def suffix(source):
    import pytest
    tests = runpy.run_path(str(source / "tests/models/test_deepseek_v41_replay_batch.py"))
    rows = {}
    for name in ("test_prompt_logprobs_requests_keep_their_rows",
                 "test_graph_steps_trim_only_piecewise_at_threshold"):
        with pytest.MonkeyPatch.context() as mp:
            state = tests["state"].__wrapped__(mp, SimpleNamespace())
            calls = []
            prepare = tests["_prepare"]

            def observe(s, b, mode):
                r, build = prepare(s, b, mode)
                if b.num_tokens in (601, 401):
                    calls.append([mode.name, b.num_tokens, b.num_tokens_after_padding,
                                  s.decoder_replay_layers.trim_threshold,
                                  len(r.rows) if r is not None else None])
                return r, build

            mp.setitem(tests[name].__globals__, "_prepare", observe)
            tests[name](state)
            rows[name] = list(dict.fromkeys(map(tuple, calls)))
    return rows


def pattern(model_path, out):
    import torch
    from tests.compile.passes import test_qk_norm_rope_fusion as t

    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    torch.manual_seed(2026)
    cfg = t.VllmConfig(
        model_config=t.ModelConfig(model=str(model_path), dtype=torch.bfloat16),
        compilation_config=t.CompilationConfig(
            mode=t.CompilationMode.VLLM_COMPILE,
            custom_ops=["+rms_norm", "+rotary_embedding"],
            pass_config=t.PassConfig(enable_qk_norm_rope_fusion=True, eliminate_noops=True)))
    stats = {}
    with t.set_current_vllm_config(cfg), cfg.kernel_config.ir_op_priority.set_priority():
        model = t.QKNormRoPETestModel(num_heads=16, num_kv_heads=8, head_dim=128,
                    eps=1e-6, is_neox=True, vllm_config=cfg, dtype=torch.bfloat16)
        with torch.no_grad():
            for norm in (model.q_norm, model.k_norm):
                norm.weight.uniform_(0.65, 1.2)
        x = torch.randn(5, 4096)
        pos = torch.tensor([3, 2, 100, 0, 302], dtype=torch.long)
        for label, q, k in (("equal", 1e-6, 1e-6), ("different", 1e-6, 1e-5),
                            ("unlisted", 2e-6, 2e-6)):
            model.q_norm.variance_epsilon = q
            model.k_norm.variance_epsilon = k
            torch._dynamo.reset()
            fusion = t.QKNormRoPEFusionPass(cfg)

            def record(side):
                def save(g):
                    (out / f"{label}-{side}.fx").write_text(str(g))
                return save

            def run(enabled):
                passes = [t.NoOpEliminationPass(cfg), t.SplitCoalescingPass(cfg)]
                if enabled:
                    passes.extend([record("before"), fusion, record("after")])
                backend = t.TestBackend(*passes, t.PostCleanupPass(cfg))
                data, positions = x.clone(), pos.clone()
                torch._dynamo.mark_dynamic(data, 0)
                torch._dynamo.mark_dynamic(positions, 0)
                return torch.compile(model, backend=backend)(data, positions)

            with torch.inference_mode():
                base, opt = run(False), run(True)
            assert torch.equal(opt[2], x[:, -1024:])
            assert fusion.matched_count == int(label == "equal")
            diffs = [(u.float() - v.float()).abs().max().item() for u, v in zip(base, opt)]
            stats[label] = [q, k, fusion.matched_count, diffs]
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--root", type=Path, default=BASE / "runs/compile")
    args = parser.parse_args()
    path = args.root.resolve() / "upstream"
    path.mkdir(exist_ok=False, parents=True)
    environment(path / "cache")
    import vllm
    assert vllm.__version__ == "0.36.0"
    for name in ("compilation/passes/fusion/qk_norm_rope_fusion.py",
                 "models/deepseek_v41/decoder_replay_layers.py",
                 "models/deepseek_v41/nvidia/model_state.py"):
        assert (args.source / "vllm" / name).read_bytes() == (Path(vllm.__file__).parent / name).read_bytes()
    sys.path.insert(0, str(args.source.resolve()))
    results = {"suffix": suffix(args.source), "pattern": pattern(args.model.resolve(), path)}
    (path / "tests.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)
