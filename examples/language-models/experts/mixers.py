"""First history mixer, reset at the start of each sequence. CPU, FP32."""
import torch
import torch.nn.functional as F


def rms(x, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def select(params, prefix):
    return {k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)}


def conv(x, w):
    # x [time, channels]. Keep just the causal portion.
    y = F.conv1d(x.T[None], w["conv1d.weight"], w.get("conv1d.bias"),
                 groups=x.shape[-1], padding=3)
    return F.silu(y[0, :, :len(x)].T)


def qwen(ids, params, *, trace=None, before_last=None, local_override=None):
    x = torch.stack([params[f"embed_tokens.weight/{i}"] for i in ids])
    w = select(params, "layers.0.linear_attn.")
    u = rms(x, 1e-6) * (1 + params["layers.0.input_layernorm.weight"])
    qkv = conv(F.linear(u, w["in_proj_qkv.weight"]), w)
    if local_override is not None:
        qkv = local_override
    q, k, v = qkv.split((2048, 2048, 4096), dim=-1)

    def heads(t):
        a = t.reshape(len(x), 16, 128)
        a = a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1e-6)
        return a.repeat_interleave(2, dim=1)

    q, k, v = heads(q) / 128**0.5, heads(k), v.reshape(len(x), 32, 128)
    beta = F.linear(u, w["in_proj_b.weight"]).sigmoid()
    dt = F.softplus(F.linear(u, w["in_proj_a.weight"]) + w["dt_bias"])
    a = (-w["A_log"].exp() * dt).exp()
    state = torch.zeros(32, 128, 128)
    rows = []
    for i in range(len(x)):
        if i == len(x) - 1 and before_last is not None:
            state = before_last
        state = a[i, :, None, None] * state
        residual = v[i] - (k[i, :, :, None] * state).sum(1)
        update = beta[i, :, None] * residual
        state += k[i, :, :, None] * update[:, None, :]
        if trace is not None:
            trace.append(state.clone())
        rows.append((q[i, :, :, None] * state).sum(1))
    z = F.linear(u, w["in_proj_z.weight"]).reshape(len(x), 32, 128)
    y = rms(torch.stack(rows), 1e-6) * w["norm.weight"] * F.silu(z)
    h = x + F.linear(y.flatten(1), w["out_proj.weight"])
    r = rms(h, 1e-6) * (1 + params["layers.0.post_attention_layernorm.weight"])
    return h, r, qkv


def nemotron(ids, params, *, trace=None, before_last=None, local_override=None):
    x = torch.stack([params[f"embeddings.weight/{i}"] for i in ids])
    w = select(params, "layers.0.mixer.")
    u = rms(x, 1e-5) * params["layers.0.norm.weight"]
    z, xbc, dt = F.linear(u, w["in_proj.weight"]).split((8192, 10240, 128), -1)
    dt = F.softplus(dt + w["dt_bias"]).clamp_min(0.001)  # torch_forward
    mixed = conv(xbc, w)
    if local_override is not None:
        mixed = local_override
    v, b, c = mixed.split((8192, 1024, 1024), -1)
    v = v.reshape(len(x), 128, 64)
    b, c = [p.reshape(len(x), 8, 128).repeat_interleave(16, dim=1) for p in (b, c)]
    a = (-w["A_log"].exp() * dt).exp()
    state = torch.zeros(128, 64, 128)
    rows = []
    for i in range(len(x)):
        if i == len(x) - 1 and before_last is not None:
            state = before_last
        state = a[i, :, None, None] * state
        state += (v[i] * dt[i, :, None])[:, :, None] * b[i, :, None, :]
        if trace is not None:
            trace.append(state.clone())
        rows.append((state * c[i, :, None, :]).sum(-1) + w["D"][:, None] * v[i])
    # Eight independent groups. Here the SiLU gate comes BEFORE normalization.
    gated = torch.stack(rows).flatten(1) * F.silu(z)
    y = rms(gated.reshape(len(x), 8, 1024), 1e-5).flatten(1) * w["norm.weight"]
    h = x + F.linear(y, w["out_proj.weight"])
    r = rms(h, 1e-5) * params["layers.1.norm.weight"]
    return h, r, mixed
