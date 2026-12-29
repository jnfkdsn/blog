"""Read one layer from the checkpoint a second time. Compute an unfused FP32 reference."""

import json
import torch
from torch.nn import functional as F
from safetensors import safe_open
from schedule.observe import wrap


def diff(device, ref):
    a, b = device.cpu().float(), ref.float()
    assert a.shape == b.shape, (a.shape, b.shape)
    e = (a - b).abs()
    return dict(
        shape=list(a.shape),
        maximum=e.max().item(),
        relative=float(e.norm() / b.norm().clamp_min(1e-20)),
        last=e[-1].max().item(),
        pair=[a[-1].flatten()[:3].tolist(), b[-1].flatten()[:3].tolist()],
    )


class Reference:
    def __init__(self, t, path):
        self.t = t
        self.path = path
        self.files = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        c = json.loads((path / "config.json").read_text())
        self.eps = c["rms_norm_eps"]
        self.theta = c["rope_theta"]
        assert (
            c["tie_word_embeddings"]
            and c["num_key_value_heads"] == 8
            and c["num_attention_heads"] == 16
        )
        self.opened = set()
        self.w = {
            key[len("model.layers.0.") : -7]: self.load(key)
            for key in self.files
            if key.startswith("model.layers.0.") and key.endswith(".weight")
        }
        self.embedding = self.load("model.embed_tokens.weight")
        m = t.model.model
        block = m.layers[0]
        attn = block.self_attn
        self.rows = {}
        checks = {}
        for dst, parts in [
            (
                "self_attn.qkv_proj",
                ["self_attn." + x + "_proj" for x in ("q", "k", "v")],
            ),
            ("mlp.gate_up_proj", ["mlp.gate_proj", "mlp.up_proj"]),
        ]:
            actual = block.get_submodule(dst).weight.detach().cpu()
            offset = 0
            for name in parts:
                src = self.w[name]
                stop = offset + len(src)
                checks[name] = [offset, stop, torch.equal(actual[offset:stop], src)]
                offset = stop
            assert offset == len(actual)
        tied = t.model.lm_head.weight.data_ptr() == m.embed_tokens.weight.data_ptr()
        assert tied and all(c[-1] for c in checks.values())
        t.emit(
            "weights",
            parts=checks,
            tied=tied,
            checkpoint_files=len(set(self.files.values())),
            reference_files=sorted(self.opened),
            embedding=list(self.embedding.shape),
        )

        # Copy immediately: rotary and fused residual additions may write in place.
        def remember(module, *names):
            def hook(mod, inputs, res):
                for name, x in zip(names, res if isinstance(res, tuple) else (res,)):
                    self.rows[name] = x.detach().clone()

            module.register_forward_hook(hook)

        remember(m.embed_tokens, "embedding")
        remember(block.input_layernorm, "norm")
        remember(attn.qkv_proj, "qkv")
        remember(attn.q_norm, "qn")
        remember(attn.k_norm, "kn")

        # get_rope shares modules. A hook on rotary_emb would see 28 layers.
        def rotated(_, inputs):
            for name, y in zip(("q", "k"), inputs):
                self.rows[name] = y.detach().clone()

        attn.attn.register_forward_pre_hook(rotated)
        t.emit(
            "rotary",
            same=sum(
                layer.self_attn.rotary_emb is attn.rotary_emb for layer in m.layers
            ),
        )
        remember(attn.attn, "context")
        remember(attn.o_proj, "out")
        remember(block.post_attention_layernorm, "norm2", "residual")
        remember(block.mlp.gate_up_proj, "gate_up")
        remember(block.mlp.act_fn, "product")
        remember(block.mlp.down_proj, "ffn")
        remember(m.norm, "final")
        self.ids = []
        self.address = []
        wrap(t.r.model_state, "compute_sample_logits", self.check)
        wrap(t.r, "prepare_attn", self.pages)

    def load(self, key):
        with safe_open(self.path / self.files[key], framework="pt", device="cpu") as f:
            self.opened.add(self.files[key])
            return f.get_tensor(key)

    def pages(self, call, b):
        tables, slots = call(b)
        assert b.num_reqs == 1
        self.ids += b.input_ids[: b.num_tokens].tolist()
        self.address += slots[0, : b.num_tokens].tolist()
        return tables, slots

    def reference(self):
        n = len(self.ids)
        w = self.w

        def linear(x, key):
            return F.linear(x, w[key].float())

        def norm(x, key):
            return (
                x
                * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt()
                * w[key].float()
            )

        angles = torch.outer(
            torch.arange(n).float(), self.theta ** (-torch.arange(64) / 64)
        )
        cos = angles.cos()[:, None, :]
        sin = angles.sin()[:, None, :]

        def rotate(x):
            a, b = x.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).flatten(1)

        h = self.embedding[self.ids].float()
        x = norm(h, "input_layernorm")
        q, k, v = [linear(x, "self_attn." + p + "_proj") for p in "qkv"]
        qn = norm(q.view(n, 16, 128), "self_attn.q_norm")
        kn = norm(k.view(n, 8, 128), "self_attn.k_norm")
        qr, kr = rotate(qn), rotate(kn)

        def heads(z):
            return z.view(n, -1, 128).transpose(0, 1)

        scores = (
            heads(qr) @ heads(kr).repeat_interleave(2, 0).transpose(-1, -2)
        ) / 128**0.5
        mask = torch.ones(n, n, dtype=torch.bool).triu(1)
        p = scores.masked_fill(mask, -torch.inf).softmax(-1)
        context = (p @ heads(v).repeat_interleave(2, 0)).transpose(0, 1).reshape(n, -1)
        out = linear(context, "self_attn.o_proj")
        r = h + out
        z = norm(r, "post_attention_layernorm")
        gate, up = [linear(z, "mlp." + part + "_proj") for part in ("gate", "up")]
        product = F.silu(gate) * up
        y = linear(product, "mlp.down_proj")
        return (
            dict(
                embedding=h,
                norm=x,
                qkv=torch.cat((q, k, v), -1),
                qn=qn,
                kn=kn,
                q=qr,
                k=kr,
                context=context,
                out=out,
                residual=r,
                norm2=z,
                gate_up=torch.cat((gate, up), -1),
                product=product,
                ffn=y,
            ),
            v,
            p,
        )

    def check(self, call, hidden):
        logits = call(hidden)
        n = len(self.ids)
        ref, v, p = self.reference()
        d = self.rows
        nr = len(d["embedding"])
        errors = {
            key: diff(d[key].reshape_as(x[-nr:]), x[-nr:]) for key, x in ref.items()
        }
        s = torch.tensor(self.address, device=hidden.device)
        kv = self.t.attn.kv_cache[s // 16, :, s % 16, :]
        kc, vc = [x.flatten(1) for x in kv.chunk(2, -1)]
        assert torch.equal(kc[-nr:], d["k"].reshape(nr, -1))
        assert torch.equal(vc[-nr:], d["qkv"][:, -1024:])
        errors.update(cache_k=diff(kc, ref["k"]), cache_v=diff(vc, v))
        # Re-read the full prefix for the last query using the device's BF16 operands.
        q = d["q"][-1].reshape(16, 128).cpu().float()
        k, v = [
            x.cpu().float().view(n, 8, 128).repeat_interleave(2, 1) for x in (kc, vc)
        ]
        att = ((q * k).sum(-1) / 128**0.5).softmax(0)
        recovered = (att.unsqueeze(-1) * v).sum(0).reshape(1, 2048)
        errors["reread"] = diff(d["context"][-1:].reshape(1, 2048), recovered)
        assert torch.equal(hidden, d["final"][-1:])
        # Isolate the vocabulary projection. Its input comes from the running model.
        vocab = torch.cat(
            [
                F.linear(hidden.cpu().float(), part.float())
                for part in self.embedding.split(4096)
            ],
            -1,
        )
        errors["vocab"] = diff(logits, vocab)
        self.t.emit(
            "layer",
            n=n,
            rows=nr,
            addresses=self.address,
            stats=errors,
            head0=att[:, 0].tolist(),
            ref0=p[0, -1].tolist(),
            top=[int(logits.argmax()), int(vocab.argmax())],
            leaders=[
                [i, float(logits[0, i]), float(vocab[0, i])]
                for i in vocab[0].topk(4).indices.tolist()
            ],
        )
        return logits
