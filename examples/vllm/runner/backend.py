"""Read the first layer and count device kernels per X,Y step."""

from collections import Counter
from contextlib import contextmanager

from schedule.observe import wrap


@contextmanager
def inspect_backend(t):
    import torch

    impl = t.attn.impl
    workspaces = []

    def write(call, layer, key, value, kv_cache, slot_mapping, *a, **kw):
        ans = call(layer, key, value, kv_cache, slot_mapping, *a, **kw)
        n = t.batch.num_tokens
        slots = slot_mapping[:n].long()
        cached = kv_cache[slots // 16, :, slots % 16, :]
        k, v = cached.chunk(2, -1)
        checks = [torch.equal(k, key[:n]), torch.equal(v, value[:n])]
        t.emit(
            "write",
            cache=list(kv_cache.shape),
            stride=list(kv_cache.stride()),
            checked=n,
            equal=checks,
        )
        assert all(checks)
        return ans

    def forward(call, layer, query, key, value, kv_cache, attn_metadata, *a, **kw):
        m = attn_metadata
        meta = dict(kind=type(m).__name__, n=m.num_actual_tokens)
        if hasattr(m, "num_decodes"):
            meta.update(
                split=[
                    m.num_decodes,
                    m.num_prefills,
                    m.num_decode_tokens,
                    m.num_prefill_tokens,
                ],
                layout=str(m.kv_cache_layout),
            )
            for name in ("decode", "prefill"):
                desc = getattr(m, name)
                if desc is None:
                    continue
                w = desc.wrapper
                buf = w._float_workspace_buffer
                # Compare live tensor views without publishing device pointers.
                for index, other in enumerate(workspaces):
                    if buf.is_set_to(other):
                        break
                else:
                    index = len(workspaces)
                    workspaces.append(buf)
                meta[name] = dict(
                    wrapper=type(w).__name__,
                    workspace=buf.numel() * buf.element_size(),
                    view=index,
                )
        else:
            meta.update(
                fa=impl.vllm_flash_attn_version,
                cu=m.query_start_loc.tolist(),
                lengths=m.seq_lens.tolist(),
                causal=bool(m.causal),
                maxima=[m.max_query_len, m.max_seq_len],
            )
        t.emit("forward", **meta)
        return call(layer, query, key, value, kv_cache, attn_metadata, *a, **kw)

    wrap(impl, "do_kv_cache_update", write)
    wrap(impl, "forward", forward)

    def step(call, *a, **kw):
        # Limit the profile to post-startup calls. No timing claims.
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            outputs = call(*a, **kw)
            torch.cuda.synchronize()
        cuda = Counter(
            e.name
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        )
        t.emit(
            "devices",
            total=sum(cuda.values()),
            kinds=len(cuda),
            kernels={
                name: count
                for name, count in cuda.items()
                if any(
                    x in name.lower()
                    for x in (
                        "flash",
                        "cache",
                        "attention",
                        "pagedkv",
                        "decode",
                        "prefill",
                    )
                )
            },
        )
        return outputs

    wrap(t.engine, "step", step)
    yield
