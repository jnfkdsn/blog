"""Paged Qwen3 backend. Debug calls are never counted as timing samples."""

import torch

from .device_pages import Store, append


class Device:
    def __init__(self, model, workspace, pages, *, audit=False, direct=True):
        self.net = model
        self.workspace = workspace
        self.audit, self.direct = audit, direct
        self.store = Store(model, range(pages))
        self.pool = self.store.pool
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

    def run(self, prefixes, plan, take):
        names = list(prefixes)
        if self.audit:
            self.old = {n: self.pool.current(n).length for n in names}
        launch = {} if self.audit else None
        self.start.record()
        logits = append(
            self.net,
            self.store,
            self.workspace,
            names,
            list(prefixes.values()),
            direct=self.direct,
            audit=launch,
            projection="all" if self.audit else tuple(take),
        )
        self.end.record()
        self.end.synchronize()
        evidence = {"stream_ms": self.start.elapsed_time(self.end)}
        if self.audit:
            evidence["launch"] = launch
            evidence["compare"] = self.compare(prefixes, logits, plan)
            logits = logits[take] if take else None
        index = {row: slot for slot, row in enumerate(take)}
        if logits is None:
            return {}, [], evidence
        # Keep the chosen ID and any score on the host only after the model call.
        values = logits.float()
        ids = values.argmax(-1)
        if not torch.isfinite(values).all():
            raise ValueError("nonfinite score")
        choices = ids.tolist()
        tokens = {n: choices[index[i]] for n, i in plan["next"].items()}
        scores = []
        if plan["score"]:
            lp = values.log_softmax(-1)
            scores = [
                float(lp[index[i], target_id])
                for (n, t, i), target_id in zip(
                    plan["score"], plan["targets"], strict=True
                )
            ]
        return tokens, scores, evidence

    def compare(self, prefixes, logits, plan):
        """Recompute from token zero, separately per request with HF's own mask."""
        rows = []
        offset = 0
        for name, ids in prefixes.items():
            table = self.pool.current(name)
            n = len(ids)
            h = self.old[name]
            assert table.length == n
            actual = logits[offset : offset + n - h].float()
            offset += n - h
            ref = self.net(torch.tensor([ids], device="cuda"), use_cache=True)
            expected = ref.logits[0, h:].float()
            # Use logical page order, independently of the optimized write indices.
            raw = self.store.kv[:, list(table.pages)]
            observed = raw.permute(0, 2, 4, 1, 3, 5).flatten(3, 4)[:, :, :, :n].float()
            kv = torch.stack(
                [
                    torch.stack([layer.keys[0], layer.values[0]])
                    for layer in ref.past_key_values.layers
                ]
            ).float()
            if not (
                torch.isfinite(observed).all()
                and torch.isfinite(kv).all()
                and torch.isfinite(actual).all()
                and torch.isfinite(expected).all()
            ):
                raise ValueError("invalid numerical reference or result")
            per_layer = (observed - kv).flatten(1).norm(dim=1) / kv.flatten(1).norm(
                dim=1
            ).clamp_min(1e-12)
            tv = (actual.softmax(-1) - expected.softmax(-1)).abs().sum(-1) / 2
            best = expected.topk(2, dim=-1)
            winner = expected.argmax(-1)  # use the same tie rule on both paths
            diff = (actual.argmax(-1) != winner).nonzero().flatten().tolist()
            rows.append(
                dict(
                    name=name,
                    start=h,
                    end=n,
                    tv=tv.tolist(),
                    kv_by_layer=per_layer.tolist(),
                    reference_last=int(expected[-1].argmax()),
                    reference_scores=[
                        [target, float(expected[target - 1 - h].log_softmax(-1)[token])]
                        for (r, target, _), token in zip(
                            plan["score"], plan["targets"], strict=True
                        )
                        if r == name
                    ],
                    mismatches=[
                        [
                            h + i,
                            int(actual[i].argmax()),
                            int(winner[i]),
                            float(best.values[i, 0] - best.values[i, 1]),
                            float(best.values[i, 0] - expected[i, actual[i].argmax()]),
                        ]
                        for i in diff
                    ],
                )
            )
        assert offset == len(logits)
        return rows
