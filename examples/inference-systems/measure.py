"""CUDA experiment for chapters 5–7. Offline weights, no downloads, no server."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import profile, ProfilerActivity
from transformers import AutoTokenizer, Qwen3ForCausalLM, __version__

from engine.qwen3 import Forward, Group, fill

HERE = Path(__file__).resolve().parent
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
MIB = 1 << 20
TEXT = "在同一张显卡上，两条请求可以共用模型权重，各自保存自己的历史。"
# Each group is (number of requests, past length, input length).
CASES = {
    **{f"d{b}x{h}": [(b, h, 1)] for b in (1, 4, 8) for h in (128, 1024, 4096)},
    "skew": [(3, 256, 1), (1, 3328, 1)],
    "two": [(3, 1024, 1), (1, 1024, 1)],
    "last": [(1, 0, 128)],
    "all": [(1, 0, 128)],
    "mix4": [(1, 0, 124), (4, 128, 1)],
    "split4": [(1, 0, 124), (4, 128, 1)],
    "mix8": [(1, 0, 120), (8, 128, 1)],
    "split8": [(1, 0, 120), (8, 128, 1)],
    "chunk32": [(1, 0, 128)],
}


def load(folder):
    for row in (HERE / "cases/qwen3.txt").read_text().splitlines():
        digest, name = row.split()
        with (folder / name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"wrong checkpoint file {name}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    tokens = tokenizer.encode(TEXT, add_special_tokens=False)
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    if free < 3900 * MIB:
        raise ValueError("Insufficient free memory to load the model with headroom")
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    net = (
        Qwen3ForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    torch.cuda.synchronize()
    params = list(net.parameters())
    assert all(p.is_cuda and p.dtype == torch.bfloat16 for p in params)
    tied = net.model.embed_tokens.weight.data_ptr() == net.lm_head.weight.data_ptr()
    assert tied
    storage = {
        p.untyped_storage().data_ptr(): p.untyped_storage().nbytes() for p in params
    }
    meta = dict(
        revision=REV,
        device=torch.cuda.get_device_name(),
        total=total,
        free_before=free,
        free_after=torch.cuda.mem_get_info()[0],
        allocated_delta=torch.cuda.memory_allocated() - before,
        load_s=time.perf_counter() - start,
        parameter_bytes=sum(storage.values()),
        tied=tied,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=__version__,
        dtype="bfloat16",
        text=TEXT,
        tokens=tokens,
    )
    return net, tokens, meta


def groups(net, tokens, spec, chunk):
    segments = []
    row = 0
    for n, h, q in spec:
        # Position zero stays zero even when the row starts on a different token.
        ids = [
            [tokens[(k + 3 * r) % len(tokens)] for k in range(h + q)]
            for r in range(row, row + n)
        ]
        row += n
        g = Group.allocate(net, torch.tensor(ids, device="cuda"))
        fill(net, g, h, chunk)
        segments.append((g, h, h + q))
    return segments


def compare(net, tokens):
    # Reference calls have no past, no cross-request batching and use the standard HF forward.
    seg = groups(net, tokens, [(1, 7, 1), (1, 0, 5), (1, 6, 3)], 4)
    all_rows = Forward(seg, "all")(net)
    original = [g.store.clone() for g, _, _ in seg]
    for g, start, end in seg:
        g.store[:, :, :, :, start:end].fill_(float("nan"))
    reordered = Forward(seg[::-1])(net).flip(0)
    offset = 0
    errors = []
    for i, (g, start, end) in enumerate(seg):
        ref = net(g.ids, use_cache=True)
        target = ref.logits[0, start:].float()
        actual = all_rows[offset : offset + end - start].float()
        offset += end - start

        def tv(x, y):
            return float((x.softmax(-1) - y.softmax(-1)).abs().sum(-1).max() / 2)

        delta = tv(actual, target)
        swapped = tv(reordered[i].float(), target[-1])
        kv = torch.stack(
            [torch.stack([c.keys, c.values]) for c in ref.past_key_values.layers]
        )
        def relative(data):
            return float((data.float() - kv.float()).norm() / kv.float().norm())

        before, after = relative(original[i]), relative(g.store)
        if not (delta < 0.04 and swapped < 0.04 and before < 0.02 and after < 0.02):
            raise ValueError((i, delta, swapped, before, after))
        errors.append(
            dict(
                history=start,
                new=end - start,
                tv=delta,
                reordered_tv=swapped,
                original_kv_l2=before,
                relative_kv_l2=after,
                actual=actual.argmax(-1).tolist(),
                reference=target.argmax(-1).tolist(),
                shape=list(g.store.shape),
            )
        )
    return errors


def trace_ops(execute):
    # Dispatcher visibility depends on whether inference mode is enabled.
    # Record ATen launches (not hardware counters), outside event timing.
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as trace:
        outputs = execute()
    ops = Counter()
    for item in trace.events():
        if item.name in ("aten::mm", "aten::addmm") or (
            "attention" in item.name
            and item.name != "aten::scaled_dot_product_attention"
        ):
            shapes = [x for x in item.input_shapes if x]
            ops[f"{item.name} {shapes}"] += 1
    return outputs, ops


def trial(net, tokens, key, args):
    spec = CASES[key]
    kv_bytes = 114688 * sum(b * (h + q) for b, h, q in spec)
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    result = dict(key=key, spec=spec, free=free, kv_bytes=kv_bytes)
    # A safety margin for the desktop, libraries and temporary tensors, not a measured maximum.
    if kv_bytes + args.reserve * MIB > free:
        return dict(result, skipped="KV + reserve exceeds free memory")
    seg = groups(net, tokens, spec, args.chunk)
    assert kv_bytes == sum(g.store.nbytes for g, _, _ in seg)
    if key.startswith("split"):
        calls = [Forward([s]) for s in seg]
    elif key == "chunk32":
        calls = [
            Forward([(seg[0][0], i, i + 32)], "last" if i == 96 else "none")
            for i in range(0, 128, 32)
        ]
    else:
        calls = [Forward(seg, "all" if key == "all" else "last")]

    def execute():
        # In split runs keep both answers, just as in a single joint call.
        answers = []
        for call in calls:
            logits = call(net)
            if logits is not None:
                answers.append(logits)
        return answers

    outputs, ops = trace_ops(execute)
    assert sum(
        n
        for name, n in ops.items()
        if name.startswith("aten::_scaled_dot_product_flash_attention ")
    ) == 28 * (4 if key == "chunk32" else len(spec)), ops
    result.update(
        ops=dict(ops),
        logits=[list(z.shape) for z in outputs],
        top=torch.cat([z.argmax(-1) for z in outputs]).tolist(),
    )
    del outputs
    for _ in range(args.warm):
        execute()
    torch.cuda.synchronize()
    result.update(
        live=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved()
    )
    torch.cuda.reset_peak_memory_stats()
    begin, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    begin.record()
    end.record()
    end.synchronize()
    samples = []
    for _ in range(args.reps):
        begin.record()
        execute()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return dict(
        result,
        ms=samples,
        peak=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument(
        "--chunk", type=int, default=256, help="history preparation chunk per request"
    )
    parser.add_argument(
        "--reserve", type=int, default=512, help="leave at least this many MiB after KV"
    )
    args = parser.parse_args()
    if min(args.warm, args.reps, args.chunk, args.reserve) < 1:
        parser.error("positive sizes required")
    keys = args.case or list(CASES)
    with (
        args.output.open("x", encoding="utf-8") as out,
        sdpa_kernel(SDPBackend.FLASH_ATTENTION),
    ):

        def save(row):
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)

        net, tokens, info = load(args.folder)
        save(
            dict(
                info,
                chunk=args.chunk,
                reserve_mib=args.reserve,
                warm=args.warm,
                reps=args.reps,
            )
        )
        print(info, flush=True)
        check = compare(net, tokens)
        print(check, flush=True)
        save(dict(comparison=check))
        for sweep, order in enumerate((keys, keys[::-1])):
            for key in order:
                result = trial(net, tokens, key, args)
                save(dict(result, sweep=sweep))
                print(
                    sweep,
                    key,
                    result.get("skipped") or statistics.median(result["ms"]),
                    flush=True,
                )


if __name__ == "__main__":
    main()
