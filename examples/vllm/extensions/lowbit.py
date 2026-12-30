"""A controlled four-bit checkpoint and two execution paths in vLLM 0.36.0."""

from shared import BASE, options, hook, save, memory, runner, delta, tensors
from port import IDS
import argparse, json, time, statistics
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from vllm.model_executor.layers.quantization.auto_awq import (
    AutoAWQConfig,
    AutoAWQMarlinLinearMethod,
    AutoAWQLinearMethod,
)

G = 128
PACK = [0, 2, 4, 6, 1, 3, 5, 7]


def pack(t):
    lanes = t.int().reshape(t.shape[0], -1, 8)[:, :, PACK]
    return (lanes << torch.arange(0, 32, 4, dtype=torch.int32)).sum(
        2, dtype=torch.int32
    )


def unpack(t):
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28])
    return ((t.long()[:, :, None] >> shifts) & 15).flatten(1).float()


def encode(weight):
    # [N,K] -> [K/G,G,N]. Include zero, quantize using the stored FP16 scale.
    n, k = weight.shape
    w = weight.T.contiguous().float().reshape(k // G, G, n)
    low = w.amin(1).clamp_max(0)
    high = w.amax(1).clamp_min(0)
    scales = ((high - low) / 15).clamp_min(2**-24).half()
    zeros = (-low / scales.float()).round().clamp(0, 15)
    q = (
        ((w / scales.float()[:, None, :]).round() + zeros[:, None, :])
        .clamp(0, 15)
        .reshape(k, n)
    )
    return dict(qweight=pack(q), qzeros=pack(zeros), scales=scales)


def decode(qweight, qzeros, scales):
    return (
        unpack(qweight) - unpack(qzeros).repeat_interleave(G, 0)
    ) * scales.float().repeat_interleave(G, 0)


def prepare(src, root):
    path = root / "int4"
    path.mkdir(parents=True)
    conf = json.loads((src / "config.json").read_text())
    conf["quantization_config"] = dict(
        quant_method="awq",
        bits=4,
        group_size=G,
        zero_point=True,
        version="gemm",
        modules_to_not_convert=["lm_head"],
    )
    (path / "config.json").write_text(json.dumps(conf))
    state = {}
    layers = 0
    groups = 0
    before = 0
    with safe_open(src / "model.safetensors", framework="pt") as f:
        for name in f.keys():
            w = f.get_tensor(name)
            if name.endswith("_proj.weight"):
                stem = name.removesuffix("weight")
                bit = encode(w)
                layers += 1
                before += w.nbytes
                groups += bit["scales"].numel()
                if name == "model.layers.0.self_attn.q_proj.weight":
                    info = dict(
                        values=w[:8, 0].float().tolist(),
                        word=int(bit["qweight"][0, 0]),
                        zero=int(bit["qzeros"][0, 0]),
                        scales=bit["scales"][0, :8].tolist(),
                        decoded=decode(**bit)[0, :8].tolist(),
                    )
                state.update({stem + k: v for k, v in bit.items()})
            else:
                state[name] = w
        save_file(state, path / "model.safetensors", metadata={"format": "pt"})
    save(
        root,
        "pack4",
        sample=info,
        layers=layers,
        groups=groups,
        before=before,
        bytes=(path / "model.safetensors").stat().st_size,
    )


def weights(layer):
    return {k: [list(t.shape), str(t.dtype)] for k, t in layer.named_parameters()}


def clock(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    y = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3, y


def capture(layer, x):
    # Check kernels on a different invocation from the timed ones.
    f = lambda: layer(x)[0]
    torch.cuda.synchronize()
    for _ in range(8):
        f()
    torch.cuda.synchronize()
    events = []
    for i in range(9):
        s, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s.record()
        for _ in range(50):
            f()
        e.record()
        e.synchronize()
        events.append(s.elapsed_time(e) * 1000 / 50)
    profile = torch.profiler
    with profile.profile(
        activities=[profile.ProfilerActivity.CPU, profile.ProfilerActivity.CUDA]
    ) as p:
        y = f()
        torch.cuda.synchronize()
    names = list(
        dict.fromkeys(
            t.name[:220]
            for t in p.events()
            if t.device_type == torch.autograd.DeviceType.CUDA
        )
    )
    return dict(us=events, median_us=statistics.median(events), kernels=names), y


def trial(src, root, case):
    from vllm import LLM, SamplingParams
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.model_executor.model_loader import base_loader
    from vllm.config import set_current_vllm_config
    import vllm.envs as env

    meta = {}

    def select(call, self, *args, **kwargs):
        method = call(self, *args, **kwargs)
        if isinstance(method, AutoAWQMarlinLinearMethod):
            meta["overrides"] = meta.get("overrides", 0) + 1
            return AutoAWQLinearMethod(self)
        return method

    if case == "awq":
        # Deliberate control, only in this process. Keep the exact same checkpoint.
        hook(AutoAWQConfig, "get_quant_method", select)

    def load(call, self, model, *args, **kwargs):
        torch.cuda.reset_peak_memory_stats()
        meta["empty"] = memory()
        z = call(self, model, *args, **kwargs)
        meta["filled"] = memory()
        meta["before"] = weights(model.model.layers[0].self_attn.qkv_proj)
        return z

    def process(call, model, *args, **kwargs):
        z = call(model, *args, **kwargs)
        meta["processed"] = memory()
        return z

    hook(DefaultModelLoader, "load_weights", load)
    hook(base_loader, "process_weights_after_loading", process)
    t = time.perf_counter()
    llm = LLM(
        **options(
            src if case == "half" else root / "int4",
            dtype="float16",
            skip_tokenizer_init=True,
        )
    )
    try:
        r = runner(llm)
        m = r.get_model()
        q = m.model.layers[0].self_attn.qkv_proj
        method = q.quant_method
        meta.update(
            ready=memory(),
            seconds=time.perf_counter() - t,
            params=sum(t.nbytes for t in m.parameters()),
            choice=r.vllm_config.model_config.quantization,
            after=weights(q),
            method=type(method).__name__,
            kernel=type(getattr(method, "kernel", None)).__name__,
            triton=env.VLLM_USE_TRITON_AWQ,
            sm=list(torch.cuda.get_device_capability()),
        )

        def send(n, length):
            req = [dict(prompt_token_ids=(IDS * 24)[:n])]
            out = llm.generate(
                req,
                SamplingParams(
                    max_tokens=length, ignore_eos=True, temperature=0, detokenize=False
                ),
                use_tqdm=False,
            )
            return list(out[0].outputs[0].token_ids)

        meta["first_ms"], meta["first"] = clock(lambda: send(11, 1))
        send(128, 16)
        meta["requests_ms"] = [clock(lambda: send(128, 16))[0] for i in range(9)]
        data = {}

        def projections(mod, args, y):
            data["x"] = args[0].detach().cpu().float()
            data["y"] = y[0].detach().cpu().float()

        def observe(call, *args, **kwargs):
            y = call(*args, **kwargs)
            data["logits"] = y[-1].detach().cpu().float()
            return y

        h = q.register_forward_hook(projections)
        hook(m, "compute_logits", observe)
        assert send(11, 1) == meta["first"]
        h.remove()
        with (root / (case + ".pt")).open("xb") as target:
            torch.save(data, target)
        raw = tensors(root / "half.pt")
        meta["half"] = {k: delta(t, raw[k]) for k, t in data.items()}
        # Reconstruct mathematical W[K,N] independently of vLLM's unpacker.
        pieces = []
        with safe_open(
            (src if case == "half" else root / "int4") / "model.safetensors",
            framework="pt",
        ) as f:
            for part in "qkv":
                name = "model.layers.0.self_attn." + part + "_proj."
                if case == "half":
                    pieces.append(f.get_tensor(name + "weight").float().T)
                else:
                    pieces.append(
                        decode(
                            *[
                                f.get_tensor(name + k)
                                for k in ("qweight", "qzeros", "scales")
                            ]
                        )
                    )
        w = torch.cat(pieces, 1)
        meta["math"] = delta(data["y"], data["x"] @ w)
        meta["timing"] = {}
        with torch.inference_mode(), set_current_vllm_config(r.vllm_config):
            for n in (1, 32, 255, 256):
                x = data["x"].repeat(24, 1)[:n]
                stat, y = capture(q, x.cuda().half())
                stat["error"] = delta(y.cpu(), x @ w)
                meta["timing"][str(n)] = stat
            if case == "marlin":
                # A real layer with a deliberately inconsistent group size.
                bad = AutoAWQConfig.from_config(
                    dict(bits=4, group_size=96, zero_point=True)
                )
                fallback = bad.get_quant_method(q, "model.layers.0.self_attn.qkv_proj")
                try:
                    fallback.create_weights(
                        torch.nn.Module(),
                        1024,
                        [2048, 1024, 1024],
                        1024,
                        4096,
                        torch.float16,
                    )
                except ValueError as e:
                    meta["bad"] = dict(method=type(fallback).__name__, error=str(e))
                else:
                    raise AssertionError("96 does not divide 1024")
        save(root, case, **meta)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["pack4", "half", "marlin", "awq"])
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    if a.case == "pack4":
        prepare(a.model, a.root)
    else:
        trial(a.model, a.root, a.case)
