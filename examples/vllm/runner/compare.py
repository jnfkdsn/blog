"""Compare aligned rows, before logits processing and before optional forcing."""

import torch
from schedule.observe import wrap

# Compare each condition directly to the specified earlier run, before sampling.
PAIRS = {
    "n15": "solo",
    "n16": "n15",
    "changed": "n16",
    "split": "n16",
    "first": "equal",
    "again": "n15",
    "common16": "common15",
    "common63": "common15",
    "long63": "n15",
}


def distribution(x, y):
    a, b = x.float(), y.float()
    probs = a.softmax(-1), b.softmax(-1)
    return dict(
        linf=float((a - b).abs().max()),
        tv=float((probs[0] - probs[1]).abs().sum() / 2),
        winners=[int(z.argmax()) for z in (a, b)],
    )


def distance(a, b):
    x = (a.float() - b.float()).abs().flatten(1)
    changed = x.ne(0).any(1)
    return [
        float(x.max()),
        float(x[-1].max()),
        int(changed.sum()),
        int(changed.int().argmax()) if changed.any() else None,
    ]


class Compare:
    def __init__(self, t, mode):
        self.t = t
        self.mode = mode
        self.base = {}
        self.keep = {}
        self.saves = {}
        self.focus = None
        m = t.model.model

        def tap(mod, *names):
            def hook(_, inputs, out):
                if self.focus is None:
                    return
                for name, y in zip(names, out if isinstance(out, tuple) else (out,)):
                    if name:
                        self.keep[name] = y[self.focus].detach().clone()

            mod.register_forward_hook(hook)

        tap(m.embed_tokens, "embed")
        for i, layer in enumerate(m.layers):
            if i < 2:
                a = layer.self_attn
                tap(layer.input_layernorm, f"norm{i}")
                tap(a.qkv_proj, f"qkv{i}")

                # get_rope caches the same module across layers; use each consumer.
                def rotated(_, inputs, j=i):
                    if self.focus is not None:
                        for label, y in zip(("q", "k"), inputs):
                            self.keep[f"{label}{j}"] = y[self.focus].detach().clone()

                a.attn.register_forward_pre_hook(rotated)
                tap(a.attn, f"context{i}")
                tap(a.o_proj, f"o{i}")
                tap(layer.post_attention_layernorm, f"norm2_{i}", f"res{i}")
                tap(layer.mlp.gate_up_proj, f"gate_up{i}")
                tap(layer.mlp.act_fn, f"product{i}")
            tap(layer, f"mlp{i}", f"residual{i}")
        tap(m.norm, "final")
        wrap(t.r, "prepare_attn", self.select)
        wrap(t.r.model_state, "compute_sample_logits", self.logits)
        if mode == "scores":
            wrap(t.r.prompt_logprobs_worker, "compute_prompt_logprobs", self.score)

    def select(self, call, b):
        tables, slots = call(b)
        self.focus = None
        self.keep = {}
        for i, uid in enumerate(b.req_ids):
            tag = self.t.names[uid]
            left, right = map(int, b.query_start_loc_np[i : i + 2])
            if self.mode == "scores":
                if tag not in ("VDefault", "VFrom63", "VFrom64"):
                    continue
                pos = b.positions[left:right].tolist()
                if 112 not in pos:
                    continue
                self.index = left + pos.index(112)
                self.focus = slice(self.index, self.index + 1)
            elif not tag.startswith("A"):
                self.index = i
                self.focus = slice(left, right)
            else:
                continue
            if self.mode == "neighbors":
                seq = int(b.seq_lens[i])
                positions = torch.arange(seq, device=b.positions.device)
                self.history_slots = (
                    tables[0][i, positions // 16].long() * 16 + positions % 16
                )
            self.tag = tag
            break
        return tables, slots

    def report(self, logits, key, baseline):
        z = logits[self.index].clone()
        rows = self.keep
        if self.tag == baseline:
            self.base[key] = (rows, z)
        ref, v = self.base[key]
        assert ref.keys() == rows.keys()
        if self.tag in ("n15", "n16", "VDefault", "VFrom63") and key != "next":
            self.isolate(rows, key)
        if self.mode == "neighbors":
            s = self.history_slots
            history = torch.stack(
                [
                    layer.self_attn.attn.kv_cache[s // 16, :, s % 16, :]
                    for layer in self.t.model.model.layers
                ]
            )
            if self.tag == baseline:
                self.saves["kv", key] = history
            delta = (
                (history.float() - self.saves["kv", key].float())
                .abs()
                .flatten(2)
                .amax(-1)
            )
            self.t.emit(
                "history",
                name=self.tag,
                phase=key,
                slots=s.tolist(),
                maxima=delta.amax(1).tolist(),
                changed=delta.ne(0).sum(1).tolist(),
            )
            self.compare_pair(key, z, history)
        self.t.emit(
            "comparison",
            name=self.tag,
            reference=baseline,
            phase=key,
            row=self.index,
            top=[[i, float(z[i])] for i in z.float().topk(4).indices.tolist()],
            pair=z[[12095, 26081]].tolist(),
            distribution=distribution(v, z),
            stages={k: distance(ref[k], rows[k]) for k in ref},
        )
        return z

    def isolate(self, rows, key):
        # Hold the real target rows in front, varying total rows and placement.
        x, y = rows["product0"], rows["mlp0"]
        w = self.t.model.model.layers[0].mlp.down_proj.weight
        values = {}
        for n in (17, 32, 33, 64):
            for start in sorted({0, n - len(x)}):
                other = x.new_zeros(n, x.shape[1])
                other[start : start + len(x)] = x
                result = torch.nn.functional.linear(other, w)[start : start + len(x)]
                values[f"{n}@{start}"] = distance(y, result)[:2]
        self.t.emit("isolated", name=self.tag, source_rows=len(x), errors=values)

    def compare_pair(self, phase, z, history):
        if self.tag in PAIRS.values():
            # The hooks and gather already made copies. Keep both phases separate.
            self.saves[self.tag, phase] = self.keep, z, history
        left = PAIRS.get(self.tag)
        if left is None:
            return
        ref, v, kv = self.saves[left, phase]
        assert ref.keys() == self.keep.keys() and kv.shape == history.shape
        self.t.emit(
            "pair",
            names=[left, self.tag],
            phase=phase,
            stages={k: distance(ref[k], self.keep[k])[0] for k in ref},
            kv=(kv.float() - history.float()).abs().flatten(1).amax(1).tolist(),
            columns=int(v.ne(z).sum()),
            **distribution(v, z),
        )

    def projection(self, hidden, z):
        # Project the very same final hidden row, first alone, then with a
        # zero row on either side. Bypass the observer for production calls.
        single = self.base["first"][1]
        col = int((single.float() - z.float()).abs().argmax())

        # FP32 can lose the change of the softmax denominator. Measure both
        # signs separately, and let the reader recompute in the logit domain.
        def mass(dtype):
            a, b = (v.to(dtype).softmax(-1) for v in (single, z))
            delta = a.double() - b.double()
            return dict(
                positive=float(delta.clamp_min(0).sum()),
                negative=float((-delta).clamp_min(0).sum()),
                tv=float(delta.abs().sum() / 2),
                at_column=[float(a[col]), float(b[col])],
            )

        different = single.ne(z)
        anchor = float(torch.maximum(single.max(), z.max()))
        columns = different.nonzero().flatten()
        # All unchanged columns can be grouped into one bin, as their
        # probabilities change by the same factor after renormalization.
        changed = list(
            zip(columns.tolist(), single[columns].tolist(), z[columns].tolist())
        )
        trials = []
        for count, index in [(1, 0), (2, 0), (2, 1)]:
            x = hidden.new_zeros(count, hidden.shape[1])
            x[index] = hidden[self.index]
            y = self.t.model.compute_logits(x)[index]
            trials.append(
                dict(
                    rows=count,
                    row=index,
                    vs_solo=float((y.float() - single.float()).abs().max()),
                    vs_n15=float((y.float() - z.float()).abs().max()),
                )
            )
        self.t.emit(
            "vocabulary",
            column=col,
            logits=[float(v[col]) for v in (single, z)],
            fp32=mass(torch.float32),
            fp64=mass(torch.float64),
            anchor=anchor,
            unchanged_mass=float((single[~different].double() - anchor).exp().sum()),
            changed=changed,
            trials=trials,
        )

    def logits(self, call, hidden):
        logits = call(hidden)
        if self.mode == "neighbors":
            stage = "first" if len(self.keep["embed"]) == 17 else "next"
            assert torch.equal(hidden[self.index], self.keep["final"][-1])
            z = self.report(logits, stage, "solo")
            if self.tag == "n15" and stage == "first":
                self.projection(hidden, z)
        return logits

    def score(self, call, logits_fn, hidden, *args, **kw):
        if self.focus is None:
            return call(logits_fn, hidden, *args, **kw)

        def measure(x):
            out = logits_fn(x)
            assert len(x) == len(hidden)
            z = self.report(out, "target113", "VDefault")
            if self.tag == "VDefault":
                self.saves["row"] = x[self.index].clone()

            def lp(y):
                return float(y.float().log_softmax(-1)[913])

            # Hold all other rows and the projection shape fixed, replace just
            # the hidden input at position 112. Never modify the engine's input.
            alt = x.clone()
            alt[self.index] = self.saves["row"]
            other = logits_fn(alt)[self.index]
            self.t.emit(
                "swap",
                name=self.tag,
                rows=len(x),
                local=self.index,
                logp=lp(z),
                using_default=lp(other),
                delta_default=distribution(self.base["target113"][1], other),
            )
            return out

        return call(measure, hidden, *args, **kw)
