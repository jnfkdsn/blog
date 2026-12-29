"""Join scheduler decisions to state slots, device rows, candidates and deliveries."""

from schedule.observe import Trace, wrap


class RunnerTrace(Trace):
    def __init__(self, engine, fp, mode, opts):
        super().__init__(engine, fp, mode, opts)
        self.engine = engine
        self.names = {}
        self.mode = mode
        self.r = r = (
            engine.engine_core.engine_core.model_executor.driver_worker.model_runner
        )
        self.model = r.get_model()
        self.attn = self.model.model.layers[0].self_attn.attn
        self.emit(
            "runner",
            module=type(r).__module__,
            model=type(self.model).__name__,
            impl=type(self.attn.impl).__name__,
            decode=r.decode_query_len,
        )
        self.emit("available", free=list(r.req_states.free_indices))
        wrap(r, "finish_requests", self.release)
        wrap(r, "sample", self.valid)
        if mode in ("raw", "processed"):
            wrap(r.sampler, "_sample_random", self.choice)

    def add(self, name, uid, *args):
        self.names[uid] = name
        super().add(name, uid, *args)

    def emit(self, event, **data):
        if event in (
            "probe",
            "evict",
            "allocate",
            "lookup",
            "before",
            "settled",
            "prompt_logits",
        ):
            return
        if event == "decision":
            data.pop("active")
            data.pop("pool")
        super().emit(event, **data)

    def release(self, call, msg):
        m = self.r.req_states.req_id_to_index
        before = dict(m)
        out = call(msg)
        self.emit("release", before=before, remaining=dict(m))
        return out

    def inputs(self, call, input_batch):
        result = super().inputs(call, input_batch)
        b = input_batch
        s = self.r.req_states
        idx = b.idx_mapping[: b.num_reqs].long()
        i = idx.tolist()
        self.emit(
            "gather",
            resident=dict(s.req_id_to_index),
            idx=i,
            start=s.num_computed_tokens.gpu[idx].tolist(),
            prompt=s.prompt_len.np[i].tolist(),
            prefill=s.prefill_len.np[i].tolist(),
            total=s.total_len.gpu[idx].tolist(),
            seq=b.seq_lens[: b.num_reqs].tolist(),
            expanded=b.expanded_idx_mapping.tolist(),
            cu=b.cu_num_logits.tolist(),
        )
        return result

    def valid(self, call, *a, **kw):
        out, num, reject = call(*a, **kw)
        self.emit(
            "valid",
            candidate=out.sampled_token_ids.flatten().tolist(),
            count=num.tolist(),
            rejected=reject.tolist(),
        )
        return out, num, reject

    def sample(self, call, hidden, *a, **kw):
        out = super().sample(call, hidden, *a, **kw)
        self.emit(
            "project",
            shape=list(out.shape),
            dtype=str(out.dtype),
            argmax=out.argmax(-1).tolist(),
        )
        if self.mode in ("raw", "processed"):
            self.raw = out.clone()
        return out

    def choice(self, call, logits, expanded, idx, pos, k, p, fused):
        import torch

        token, masked = call(logits, expanded, idx, pos, k, p, fused)
        values = []
        for raw, changed, tid in zip(
            self.raw, masked, token.flatten().tolist(), strict=True
        ):
            ids = raw.float().topk(8).indices.tolist()
            if tid not in ids:
                ids.append(tid)
            v = changed[ids].tolist()

            def lp(x):
                return float(torch.log_softmax(x.float(), -1)[tid])

            values.append(
                dict(
                    ids=ids,
                    raw=raw[ids].tolist(),
                    processed=[None if x == float("-inf") else x for x in v],
                    finite=int(torch.isfinite(changed).sum()),
                    tid=tid,
                    logp=[lp(raw), lp(changed)],
                )
            )
        self.emit("choice", fused=fused, pos=pos.tolist(), rows=values)
        return token, masked

    def deliver(self, outputs):
        if self.mode in ("raw", "processed"):
            for item in outputs:
                o = item.outputs[0]
                self.emit(
                    "reply",
                    name=item.request_id,
                    finish=o.finish_reason,
                    stop=o.stop_reason,
                    targets=[
                        [i, d[i].logprob]
                        for i, d in zip(o.token_ids, o.logprobs or [], strict=True)
                    ],
                )
        super().deliver(outputs)
