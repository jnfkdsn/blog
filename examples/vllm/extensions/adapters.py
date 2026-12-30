"""Single-layer synthetic LoRA. Eager arithmetic and uninstrumented-layer graph replay."""

from shared import BASE, options, hook, save, runner, delta
from port import IDS
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import save_file
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def fixtures(root):
    tensors = {}
    requests = {0: None}
    for key in (11, 22, 33):
        path = root / str(key)
        path.mkdir(parents=True)
        g = torch.Generator().manual_seed(key)
        A, B = [
            (torch.randn(*shape, generator=g) * 0.065).bfloat16()
            for shape in ((8, 1024), (2048, 8))
        ]
        stem = "base_model.model.model.layers.0.self_attn.q_proj."
        save_file(
            {stem + "lora_A.weight": A, stem + "lora_B.weight": B},
            path / "adapter_model.safetensors",
        )
        (path / "adapter_config.json").write_text(
            json.dumps(
                dict(
                    r=8,
                    lora_alpha=16,
                    target_modules=["q_proj"],
                    bias="none",
                    peft_type="LORA",
                    task_type="CAUSAL_LM",
                    base_model_name_or_path="Qwen/Qwen3-0.6B",
                )
            )
        )
        requests[key] = LoRARequest("lab-" + str(key), key, str(path.resolve()))
        tensors[key] = (A.float(), B.float())
    return tensors, requests


def collect(llm, root, case, tensors, requests):
    r = runner(llm)
    mgr = r.lora_manager._adapter_manager
    result = {}
    graphs = []

    def dispatch(
        call, num_reqs, num_tokens, uniform_token_count, num_active_loras, **kw
    ):
        d = call(num_reqs, num_tokens, uniform_token_count, num_active_loras, **kw)
        steps.append(
            dict(
                n=num_tokens,
                active=num_active_loras,
                mode=d.cg_mode.name,
                capacity=d.num_tokens,
                case=d.num_active_loras,
                replays=[],
            )
        )
        return d

    def replay(call, g, *a, **kw):
        if g not in graphs:
            graphs.append(g)
        steps[-1]["replays"].append(graphs.index(g))
        return call(g, *a, **kw)

    def admit(call, req, *args, **kw):
        # One local ordinal per admitted request, even for identical prompts.
        key = req.lora_request.lora_int_id if req.lora_request else 0
        requested[req.request_id] = (
            len(requested),
            key,
            tuple(map(int, req.prompt_token_ids)),
        )
        return call(req, *args, **kw)

    hook(llm.llm_engine.engine_core, "add_request", admit)

    def mapping(call, req_ids, idx_mapping, num_scheduled_tokens, num_logits):
        z = call(req_ids, idx_mapping, num_scheduled_tokens, num_logits)
        assert all(n == 1 for n in num_logits)
        rows = [requested[k] for k in req_ids]
        assert list(z[0]) == [row[1] for row in rows]
        steps[-1].update(
            owners=[row[0] for row in rows],
            slots=idx_mapping.tolist(),
            lengths=num_scheduled_tokens.tolist(),
            head=list(map(int, z[0])),
            tokens=list(map(int, z[1])),
        )
        return z

    def active(call, *args):
        out = call(*args)
        steps[-1].update(
            gpu=list(mgr.lora_index_to_id), cpu=sorted(mgr.list_adapters())
        )
        return out

    hook(r.cudagraph_manager, "dispatch", dispatch)
    hook(r.lora_state, "make_lora_inputs", mapping)
    hook(r, "_set_active_loras", active)
    orig = torch.cuda.CUDAGraph.replay
    torch.cuda.CUDAGraph.replay = lambda g, *a, **kw: replay(orig, g, *a, **kw)
    model = r.get_model()
    ref = {}
    if case == "lora":
        q = model.model.layers[0].self_attn.qkv_proj
        W = q.base_layer.weight.detach().float().cpu()

        def check(mod, args, out):
            cur = steps[-1]
            count = len(cur["tokens"])
            x = args[0][:count].detach().float().cpu()
            y = out[0][:count].detach().float().cpu()
            plain = x @ W.T
            expected = plain.clone()
            for key, (a, b) in tensors.items():
                rows = torch.tensor(cur["tokens"]) == key
                expected[rows, :2048] += 2 * (x[rows] @ a.T) @ b.T
            cur.update(
                check=delta(y, expected),
                ignored=delta(y, plain),
                kv=delta(y[:, 2048:], plain[:, 2048:]),
            )
            if not ref and count == 33:
                ref["base"] = y
            if count == 33 and len(cur["head"]) == 1:
                cur["changed"] = [
                    delta(s, t)["rel"]
                    for s, t in zip(
                        y.split([2048, 1024, 1024], 1),
                        ref["base"].split([2048, 1024, 1024], 1),
                    )
                ]

        q.register_forward_hook(check)

    # Observe the output head AFTER replay, never transfer tensors within capture.
    baseline = root / "solo.pt"
    reference = (
        {}
        if case == "lora"
        else torch.load(baseline, map_location="cpu", weights_only=True)
    )

    def logits(call, *a, **kw):
        y = call(*a, **kw)
        cur = steps[-1]
        cur.update(match=[], other=[], rounds=[])
        for owner, row in zip(cur["owners"], y.detach().float().cpu(), strict=True):
            _, key, prompt = list(requested.values())[owner]
            nth = sum(owner in q["owners"] for q in steps[:-1])
            code = (key, prompt, nth)
            cur["rounds"].append(nth)
            if code not in reference:
                assert case == "lora" and len(cur["head"]) == 1 and len(requested) == 1
                reference[code] = row.clone()
            good = torch.isfinite(reference[code])
            assert torch.equal(good, torch.isfinite(row))
            cur["match"].append(delta(row[good], reference[code][good]))
            # Counterfactual swaps for two same-prompt families with identical outputs.
            other = (22 - key, prompt, nth)
            if key in (0, 22) and other in reference:
                cur["other"].append(delta(row[good], reference[other][good]))
            else:
                cur["other"].append(None)
        return y

    hook(model, "compute_logits", logits)
    try:

        def send(tag, keys, lens=None):
            nonlocal steps, requested
            steps = []
            requested = {}
            prompts = [
                dict(prompt_token_ids=(IDS * 3)[:n]) for n in (lens or [33] * len(keys))
            ]
            batch = llm.generate(
                prompts,
                SamplingParams(temperature=0, max_tokens=2, ignore_eos=True),
                lora_request=[requests[k] for k in keys],
                use_tqdm=False,
            )
            assert [(k, list(p)) for _, k, p in requested.values()] == [
                (k, item["prompt_token_ids"])
                for k, item in zip(keys, prompts, strict=True)
            ]
            result[tag] = dict(
                keys=keys,
                lengths=lens or [33] * len(keys),
                steps=steps,
                hit=[b.num_cached_tokens for b in batch],
                outputs=[list(b.outputs[0].token_ids) for b in batch],
            )

        steps = []
        requested = {}
        for tag, key in [
            ("base", 0),
            ("a", 11),
            ("b", 22),
            ("again", 11),
            ("c", 33),
            ("back", 22),
        ]:
            send(tag, [key])
        for tag, keys in [
            ("mixed", [0, 11, 22]),
            ("reverse", [22, 11, 0]),
            ("two", [11, 22]),
            ("with_base", [0, 11]),
            ("twice", [22, 22]),
        ]:
            llm.reset_prefix_cache()
            send(tag, keys)
        for key, n in [(0, 7), (22, 17)]:
            llm.reset_prefix_cache()
            send("solo" + str(n), [key], [n])
        llm.reset_prefix_cache()
        send("length", [11, 0, 22], [33, 7, 17])
        llm.reset_prefix_cache()
        send("limit", [11, 22, 33, 0])
        if case == "lora":
            with (baseline).open("xb") as target:
                torch.save(reference, target)
        save(root, case, cases=result, buckets=r.lora_capture_cases)
    finally:
        torch.cuda.CUDAGraph.replay = orig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["lora", "lora_graph"])
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    tensors, requests = fixtures(a.root / a.case)
    cfg = options(
        a.model,
        enable_lora=True,
        skip_tokenizer_init=True,
        max_loras=2,
        max_cpu_loras=3,
        max_lora_rank=8,
        enable_prefix_caching=True,
        specialize_active_lora=True,
        lora_target_modules=["q_proj"],
    )
    if a.case == "lora_graph":
        cfg.update(
            enforce_eager=False,
            compilation_config=dict(
                mode=0,
                cudagraph_mode="FULL_DECODE_ONLY",
                decode_cudagraph_capture_request_sizes=[1, 2, 4],
                cudagraph_num_of_warmups=1,
                cudagraph_specialize_lora=True,
            ),
        )
    llm = LLM(**cfg)
    try:
        collect(llm, a.root, a.case, tensors, requests)
    finally:
        llm.llm_engine.engine_core.shutdown()
