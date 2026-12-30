"""Run prepare, hf, native, packed, wrong and missing in separate processes."""

from shared import BASE, options, save, tensors, memory, runner, delta, hook
import argparse
import json
from pathlib import Path
import time
from safetensors import safe_open
from safetensors.torch import save_file
import torch

IDS = [785, 1850, 1616, 311, 3960, 264, 501, 15473, 4128, 374, 311]
ARCH = dict(packed="GroupedQwen", wrong="SwappedQwen", missing="IncompleteQwen")


def prepare(src, root):
    folder = root / "grouped"
    folder.mkdir(parents=True)
    c = json.loads((src / "config.json").read_text())
    assert (
        c["num_hidden_layers"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["head_dim"],
        c["hidden_size"],
    ) == (28, 16, 8, 128, 1024)
    c["architectures"] = ["GroupedQwen"]
    (folder / "config.json").write_text(json.dumps(c))
    # Separate local CPU measurements. Reading through the OS cache is possible.
    start = time.perf_counter()
    raw = (src / "model.safetensors").read_bytes()
    read = time.perf_counter() - start
    size = len(raw)
    del raw
    conversion = 0.0
    sizes = []
    index = {}
    with safe_open(src / "model.safetensors", framework="pt") as f:
        for part in [0, 1]:
            chunk = {}
            for name in f.keys():
                layer = (
                    int(name.split(".")[2]) if name.startswith("model.layers.") else 0
                )
                if (layer >= 14) != bool(part):
                    continue
                if name.endswith((".k_proj.weight", ".v_proj.weight")):
                    continue
                if name.endswith(".q_proj.weight"):
                    stem = name.removesuffix("q_proj.weight")
                    t = time.perf_counter()
                    qkv = [
                        f.get_tensor(stem + z + "_proj.weight").view(8, -1, 128, 1024)
                        for z in "qkv"
                    ]
                    chunk[stem + "by_group.weight"] = torch.cat(qkv, dim=1)
                    conversion += time.perf_counter() - t
                else:
                    chunk[name] = f.get_tensor(name)
            filename = f"model-{part + 1:05}-of-00002.safetensors"
            save_file(chunk, folder / filename, metadata={"format": "pt"})
            sizes.append((folder / filename).stat().st_size)
            index.update({k: filename for k in chunk})
            del chunk
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    save(
        root,
        "prepare",
        sizes=sizes,
        read_s=read,
        conversion_s=conversion,
        source_bytes=size,
        keys=len(index),
    )


@torch.inference_mode()
def reference(src, root):
    import transformers

    m = transformers.Qwen3ForCausalLM.from_pretrained(
        src, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    refs = {}

    def tap(name):
        def record(module, args, y):
            refs[name] = y.squeeze(0).clone()

        return record

    for tag in "qkv":
        getattr(m.model.layers[0].self_attn, tag + "_proj").register_forward_hook(
            tap(tag)
        )
    for i, b in enumerate(m.model.layers):
        b.register_forward_hook(tap(str(i)))
    out = m(torch.tensor([IDS]), use_cache=False, output_hidden_states=True)
    refs["hidden"] = out.hidden_states[-1].squeeze(0)
    refs["logits"] = out.logits[0, -1].float()
    with (root / "hf.pt").open("xb") as target:
        torch.save(refs, target)
    save(
        root,
        "hf",
        ids=IDS,
        layers=len(m.model.layers),
        implementation="eager",
        dtype=str(m.dtype),
        transformers=transformers.__version__,
        winner=int(refs["logits"].argmax()),
    )


def comparison(rows, ref):
    return {k: delta(x, ref[k]) for k, x in rows.items()}


def collect(src, root, tag):
    from vllm import LLM, SamplingParams, ModelRegistry
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    config = {}
    if tag != "native":
        for arch in ARCH.values():
            ModelRegistry.register_model(arch, "grouped:" + arch)
        config = dict(hf_overrides={"architectures": [ARCH[tag]]})
    observed = {}

    def timed(call, self, *args, **kw):
        observed["allocated_before_load"] = memory()[0]
        t = time.perf_counter()
        try:
            return call(self, *args, **kw)
        finally:
            observed["allocated_after_load"] = memory()[0]
            observed["fill_s"] = time.perf_counter() - t

    hook(DefaultModelLoader, "load_weights", timed)
    start = time.perf_counter()
    model_path = src if tag == "native" else root / "grouped"
    try:
        llm = LLM(**options(model_path, skip_tokenizer_init=True, **config))
    except Exception as err:
        if tag != "missing" or "qkv_proj" not in str(err):
            raise
        return save(
            root, tag, error=type(err).__name__, message=str(err).splitlines()[0][:350]
        )
    try:
        if tag == "missing":
            raise AssertionError("missing shard not detected")
        allocated, peak = memory()
        startup = time.perf_counter() - start
        r = runner(llm)
        m = r.get_model()
        rows = {}

        def generate():
            return (
                llm.generate(
                    [dict(prompt_token_ids=IDS)],
                    SamplingParams(max_tokens=1, temperature=0, detokenize=False),
                    use_tqdm=False,
                )[0]
                .outputs[0]
                .token_ids[0]
            )

        first = time.perf_counter()
        winner = generate()
        memory()
        first = time.perf_counter() - first

        def record(module, args, y):
            qkv = y[0].clone()
            for label, x in zip("qkv", qkv.split([2048, 1024, 1024], dim=1)):
                rows[label] = x

        m.model.layers[0].self_attn.qkv_proj.register_forward_hook(record)
        for i, block in enumerate(m.model.layers):

            def layer(_, args, out, i=i):
                # The MLP result and the running residual are separate until the next fused add.
                rows[str(i)] = (out[0] + out[1]).clone()

            block.register_forward_hook(layer)

        def head(_, args, y):
            rows["hidden"] = y[0].clone()

        m.model.norm.register_forward_hook(head)

        def logits(call, *args, **kw):
            y = call(*args, **kw)
            rows["logits"] = y[-1].float().clone()
            return y

        hook(m, "compute_logits", logits)
        assert generate() == winner
        rows = {k: v.cpu() for k, v in rows.items()}
        assert len(rows) == 33 and int(rows["logits"].argmax()) == winner
        with (root / f"{tag}.pt").open("xb") as target:
            torch.save(rows, target)
        n = sum(1 for _ in m.named_parameters())
        bad = []
        with safe_open(src / "model.safetensors", framework="pt") as f:
            for i, block in enumerate(m.model.layers):
                qkv = block.self_attn.qkv_proj.weight.detach().cpu()
                for z, y in zip("qkv", qkv.split([2048, 1024, 1024])):
                    key = f"model.layers.{i}.self_attn.{z}_proj.weight"
                    if not torch.equal(f.get_tensor(key), y):
                        bad.append(key)
        ref = tensors(root / "hf.pt")
        native = tensors(root / "native.pt")
        save(
            root,
            tag,
            arch=type(m).__name__,
            runner=type(r).__module__,
            restored=len(getattr(m, "restored", [])),
            parameters=n,
            bad=bad,
            winner=winner,
            allocated=allocated,
            peak=peak,
            startup_s=startup,
            first_s=first,
            **observed,
            reference=comparison(rows, ref),
            native=comparison(rows, native),
        )
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["prepare", "hf", "native", *ARCH])
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE)
    a = p.parse_args()
    if a.case == "prepare":
        prepare(a.model, a.root)
    elif a.case == "hf":
        reference(a.model, a.root)
    else:
        collect(a.model, a.root, a.case)
