"""Local CPU P -> D. NIXL READs move KV. A private Pipe carries metadata and pins."""
import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

os.environ["UCX_TLS"] = "tcp,self"
os.environ["UCX_NET_DEVICES"] = "lo"

import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache
from nixl._api import nixl_agent, nixl_agent_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import PROMPT, TEXT

WEIGHT = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
SHAPE = (28, 2, 1, 8, 27, 128)


def digest(layer):
    return hashlib.sha256(layer.contiguous().numpy().tobytes()).hexdigest()


def pack(x):
    scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30).contiguous()
    code = (x / scale).round().clamp(-127, 127).to(torch.int8)
    return torch.cat((code, scale.view(torch.int8)), -1)


def unpack(x):
    scale = x[..., 128:].contiguous().view(torch.float32)
    return x[..., :128].float() * scale


def open_model(folder):
    return AutoModelForCausalLM.from_pretrained(
        folder, attn_implementation="eager", dtype=torch.float32, local_files_only=True
    ).eval()


def agent(name):
    return nixl_agent(name, nixl_agent_config(
        backends=["UCX"], enable_prog_thread=True, enable_listen_thread=False
    ))


def recv(pipe):
    if not pipe.poll(100):
        raise TimeoutError("local peer")
    return pipe.recv()


@torch.no_grad()
def producer(folder, pipe):
    model = open_model(folder)
    result = model(torch.tensor([PROMPT]), logits_to_keep=1, use_cache=True)
    first = int(result.logits[0, -1].argmax())
    full = torch.stack([torch.stack([t.keys, t.values]) for t in result.cache.layers])
    assert full.shape == SHAPE and first == 576
    # A second, packed object models an independently advertised 16-token hit.
    objects = {(27, False): full, (16, False): full[..., :16, :].contiguous(),
               (27, True): pack(full)}
    a = agent("P")
    regs = [a.register_memory([obj]) for obj in objects.values()]
    pipe.send((a.get_agent_metadata(), first))
    generation = 5
    while True:
        query = recv(pipe)
        if query == "stop":
            break
        length, epoch, group, compressed = query
        if epoch != generation:
            pipe.send("miss")
            continue
        obj = objects[length, compressed]
        blocks = [a.get_serialized_descs(a.get_xfer_descs(list(part)))
                  for part in obj.split(group)]
        pipe.send((blocks, [digest(t) for t in obj]))
        # The server retains all three objects throughout the trials. The pin
        # protocol would allow eviction after release, it does not test a DMA abort.
        assert recv(pipe) == ("release", length, epoch)
        pipe.send("unpinned")
    for reg in regs:
        a.deregister_memory(reg)
    pipe.send("closed")


def reference(model):
    tokens = PROMPT.copy()
    rows = []
    for _ in range(4):
        row = model(torch.tensor([tokens]), use_cache=False, logits_to_keep=1).logits[0, -1]
        rows.append(row.clone())
        tokens.append(int(row.argmax()))
    assert tokens[-4:] == [576, 3538, 702, 264]
    return torch.stack(rows), tokens[-4:]


def trial(model, a, remote, pipe, first, mode, out):
    short = mode in ("prefix", "expired")
    length = 16 if short else 27
    group = 7 if mode == "window" else 28
    epoch = 4 if mode == "expired" else 5
    compressed = mode == "int8"
    pipe.send((length, epoch, group, compressed))
    reply = recv(pipe)
    cache = DynamicCache(config=model.config)
    trace, bad, hooks, pending = [], [], [], {}
    transferred = workspace = 0
    if reply != "miss":
        objects, checks = reply
        count = len(objects)
        slots = torch.empty((min(count, 2), group, 2, 1, 8, length, 132 if compressed else 128),
                            dtype=torch.int8 if compressed else torch.float32)
        workspace = slots.nbytes
        registration = a.register_memory([slots])

        def post(i):
            nonlocal transferred
            slot = i % len(slots)
            assert slot not in pending
            dst = slots[slot].fill_(0 if compressed else float("nan"))
            layers = list(dst)
            if mode == "swap":
                layers[0], layers[1] = layers[1], layers[0]
            local = a.get_xfer_descs(layers)
            source = a.deserialize_descs(objects[i])
            op = a.initialize_xfer("READ", local, source, remote, backends=["UCX"])
            state = a.transfer(op)
            pending[slot] = i, op, state, local, source
            trace.append(["post", i, slot, state])
            transferred += dst.nbytes

        def install(i):
            slot = i % len(slots)
            target, op, state, *_ = pending.pop(slot)
            assert target == i
            until = time.monotonic() + 25
            while state == "PROC" and time.monotonic() < until:
                state = a.check_xfer_state(op)
                time.sleep(0.0001)
            assert state == "DONE"
            trace.append(["done", i, slot])
            a.release_xfer_handle(op)
            for j, part in enumerate(slots[slot]):
                layer = group * i + j
                if digest(slots[slot, j]) != checks[layer]:
                    # Only this deliberately isolated negative control goes on.
                    assert mode == "swap"
                    bad.append(layer)
                keys, values = unpack(part) if compressed else part
                cache.update(keys.clone(), values.clone(), layer)
            trace.append(["copied", i, slot])
            if i + len(slots) < count:
                post(i + len(slots))

        def before_group(i):
            def before(module, args):
                if i:
                    install(i)
                assert cache.get_seq_length(i * group) == length
                trace.append(["enter", i, i * group])
            return before

        for i in range(len(slots)):
            post(i)
        if count > len(slots):
            trace.append(["no_slot", len(slots)])
        install(0)  # Model-level positions and causal mask consult the first layer.
        for i in range(count):
            hooks.append(model.model.layers[group * i].register_forward_pre_hook(before_group(i)))
    else:
        assert mode == "expired"
        trace.append(["stale", epoch])
        length = 0

    def step(ids):
        res = model(torch.tensor([ids]), cache=cache, use_cache=True, logits_to_keep=1)
        return res.logits[0, -1].clone()

    ids = PROMPT[length:] if short else [first]
    rows = [step(ids)]
    for hook in hooks:
        hook.remove()
    assert not pending
    if length:
        a.deregister_memory(registration)
        pipe.send(("release", length, epoch))
        assert recv(pipe) == "unpinned"
        trace.append(["released"])
    if short:
        assert int(rows[0].argmax()) == first
    # Compare distributions at identical inputs even if a negative control diverges.
    for token in ([576] if short else []) + [3538, 702]:
        rows.append(step([token]))
    assert all(layer.keys.shape[-2] == 30 for layer in cache.layers)
    measured = torch.stack(rows)
    torch.save(measured, out / (mode + ".pt"))
    return dict(cached=length, first_input=ids, payload=transferred, slots_bytes=workspace,
                mismatch=bad, trace=trace), measured


@torch.no_grad()
def consumer(args, pipe):
    model = open_model(args.model)
    ref, tokens = reference(model)
    torch.save(ref, args.out / "reference.pt")
    meta, first = recv(pipe)
    a = agent("D")
    peer = a.add_remote_agent(meta)
    report = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                  nixl=importlib.metadata.version("nixl"), weight=WEIGHT, prompt=PROMPT,
                  first=first, expected=tokens, cases={})
    for mode in ("bulk", "window", "prefix", "expired", "int8", "swap"):
        case, rows = trial(model, a, peer, pipe, first, mode, args.out)
        tv = (rows.double().softmax(-1) - ref[-len(rows):].double().softmax(-1)).abs().sum(-1)/2
        if mode == "swap":
            assert case["mismatch"] == [0, 1] and tv[0] > 0.1
        elif mode == "int8":
            assert not case["mismatch"] and torch.isfinite(tv).all() and tv.max() > 1e-4
        else:
            assert not case["mismatch"] and tv.max() < 1e-4
            assert rows.argmax(-1).tolist() == tokens[-len(rows):]
        case.update(tv=tv.tolist(), top=rows.argmax(-1).tolist())
        report["cases"][mode] = case
        print(mode, case["payload"], case["top"], case["tv"])
    a.remove_remote_agent(peer)
    pipe.send("stop")
    assert recv(pipe) == "closed"
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with (args.model / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == WEIGHT
    from tokenizers import Tokenizer
    assert Tokenizer.from_file(str(args.model / "tokenizer.json")).encode(
        TEXT, add_special_tokens=False).ids == PROMPT
    args.out.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context("spawn")
    host, sender = ctx.Pipe()
    child = ctx.Process(target=producer, args=(args.model, sender))
    child.start()
    sender.close()
    try:
        report = consumer(args, host)
    finally:
        host.close()
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join()
    assert child.exitcode == 0
    (args.out / "handoff.json").write_text(json.dumps(report, indent=2) + "\n")
