"""Chapter 50. Replay one step without changing the committed prefix."""

import gc
import hashlib
import sys
from pathlib import Path

import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import LlamaForCausalLM
from trial_files import save

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.qwen3 import Forward, Group, fill

SHA = "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"
REV = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
SPECS = {
    "short": [(8, 256)],
    "long": [(8, 4096)],
    "even": [(8, 2176)],
    "split": [(8, 2176)],
    "mix": [(4, 256), (4, 4096)],
}


def load(folder, device="cuda", dtype=torch.bfloat16, attention="sdpa"):
    with (folder / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    net, info = LlamaForCausalLM.from_pretrained(
        folder,
        local_files_only=True,
        dtype=dtype,
        attn_implementation=attention,
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"]
    net = net.eval().to(device)
    assert net.lm_head.weight is net.model.embed_tokens.weight
    assert net.config.head_dim == 64 and len(net.model.layers) == 32
    # Llama has no Q/K head normalization. Adapt just the interface; leave
    # the native forward intact as a reference. Both use split-half RoPE.
    for block in net.model.layers:
        a = block.self_attn
        assert not hasattr(a, "q_norm") and not hasattr(a, "k_norm")
        a.q_norm = torch.nn.Identity()
        a.k_norm = torch.nn.Identity()
    return net


def tokens(lo, n, length, device="cuda"):
    # Identical row IDs have identical prefixes in every shape.
    b = torch.arange(lo, lo + n, device=device)[:, None]
    t = torch.arange(length, device=device)[None, :]
    return 1 + ((1009 * b + 131 * t + 17 * t * t) % 49151)


def check(net):
    ids = tokens(0, 2, 129)
    group = Group.allocate(net, ids)
    fill(net, group, 128, 128)
    got = Forward([(group, 128, 129)])(net)
    gold = net(ids, use_cache=False, logits_to_keep=1).logits[:, -1]
    tv = (got.float().softmax(-1) - gold.float().softmax(-1)).abs().sum(-1) / 2
    assert torch.isfinite(got).all() and tv.max() < 0.05
    return dict(tv=tv.tolist(), step=got.argmax(-1).tolist(), full=gold.argmax(-1).tolist())


def prepare(net, tag):
    torch.cuda.empty_cache()
    mem = torch.cuda.mem_get_info()[0]
    need = sum(n * (h + 1) * 40960 for n, h in SPECS[tag])
    if mem < need + (1024 << 20):
        raise RuntimeError(f"need {need} KV bytes + 1 GiB scratch, free {mem}")
    groups = []
    offset = 0
    for n, h in SPECS[tag]:
        g = Group.allocate(net, tokens(offset, n, h + 1))
        fill(net, g, h, 256)
        offset += n
        groups.append((g, h, h + 1))
    assert offset == 8 and sum(g.store.nbytes for g, h, e in groups) == need
    other = None
    if tag == "split":
        g, h, e = groups[0]
        other = Forward(groups)(net)
        groups = [
            (Group(g.ids[ix], g.store[:, :, ix]), h, e) for ix in (slice(0, 4), slice(4, 8))
        ]
    step = Forward(groups)
    for _ in range(5):
        step(net)
    expected = step(net)
    split = None
    if other is not None:
        # The same queries and history may have a different Flash reduction tree
        # when split into two calls. Separate that comparison from graph replay.
        shift = (expected.float().softmax(-1) - other.float().softmax(-1)).abs().sum(-1) / 2
        assert torch.isfinite(shift).all()
        split = dict(
            tv=shift.tolist(),
            unsplit_top=other.argmax(-1).tolist(),
            max_logit=float((expected - other).abs().max()),
        )
    assert torch.isfinite(expected).all()
    saved = [g.store[:, :, :, :, h:e].clone() for g, h, e in groups]
    stream = torch.cuda.current_stream()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fixed = step(net)
    for g, h, e in groups:
        g.store[:, :, :, :, h:e].fill_(torch.nan)
    fixed.fill_(torch.nan)
    graph.replay()
    torch.testing.assert_close(fixed, expected, rtol=0, atol=0)
    for (g, h, e), target in zip(groups, saved, strict=True):
        torch.testing.assert_close(g.store[:, :, :, :, h:e], target, rtol=0, atol=0)
    for _ in range(5):
        graph.replay()
    record = dict(
        case=tag,
        shape=[(len(g.ids), h) for g, h, e in groups],
        kv=need,
        top=fixed.argmax(-1).tolist(),
        split_check=split,
        free_after_load=mem,
        eager=[],
        graph=[],
    )
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    stop.synchronize()
    for i in range(15):
        for mode in ("eager", "graph") if i % 2 == 0 else ("graph", "eager"):
            start.record()
            if mode == "eager":
                step(net)
            else:
                graph.replay()
            stop.record()
            stop.synchronize()
            record[mode].append(start.elapsed_time(stop))
    return record


@torch.inference_mode()
def run(folder, output):
    net = load(folder)
    result = dict(
        revision=REV,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        model_bytes=sum(p.nbytes for p in net.parameters()),
        trials=[],
    )
    with torch.cuda.stream(torch.cuda.Stream()), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result["reference"] = check(net)
        for tag in [*SPECS, *reversed(SPECS)]:
            record = prepare(net, tag)
            result["trials"].append(record)
            print(tag, record["kv"], record["graph"][7], flush=True)
            gc.collect()
    save(output, result)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
