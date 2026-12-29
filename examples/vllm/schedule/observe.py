"""Observe the real in-process scheduler. GPU reads synchronize. Do not time this run."""

import json


def wrap(obj, name, hook):
    original = getattr(obj, name)

    def recorded(*a, **kw):
        return hook(original, *a, **kw)

    setattr(obj, name, recorded)


class Trace:
    def __init__(self, engine, fp, tag, opts):
        self.turn = 0
        self.fp = fp
        self.prompts = {}
        self.keys = {}
        core = engine.engine_core.engine_core
        s = self.s = core.scheduler
        m = self.m = s.kv_cache_manager
        self.pool = m.block_pool
        (self.group,) = m.coordinator.single_type_managers
        r = core.model_executor.driver_worker.model_runner
        assert engine.vllm_config.model_config.hf_config.model_type == "qwen3"
        assert not s.scheduler_config.async_scheduling
        assert self.group.block_size == self.pool.hash_block_size == 16
        self.emit(
            "init",
            mode=tag,
            version="0.36.0",
            args=opts,
            scheduler=type(s).__name__,
            runner=type(r).__name__,
            budget=s.max_num_scheduled_tokens,
            capacity=self.pool.num_gpu_blocks,
            null=self.pool.null_block.block_id,
            watermark=m.watermark_blocks,
            window=s.cache_aware_window,
            full=s.scheduler_reserve_full_isl,
            block=self.group.block_size,
            pool=self.state(),
        )
        wrap(s, "schedule", self.schedule)
        wrap(s, "update_from_output", self.update)
        wrap(m, "get_computed_blocks", self.lookup)
        wrap(m, "get_num_cached_tokens", self.probe)
        wrap(m, "allocate_slots", self.allocate)
        wrap(self.pool, "_maybe_evict_cached_block", self.evict)
        wrap(r, "prepare_attn", self.inputs)
        wrap(r.model_state, "compute_sample_logits", self.sample)
        wrap(r.prompt_logprobs_worker, "compute_prompt_logprobs", self.score)

    def emit(self, event, **data):
        record = dict(t=self.turn, event=event, **data)
        print(
            json.dumps(record, separators=(",", ":"), allow_nan=False),
            file=self.fp,
            flush=True,
        )

    def label(self, key):
        # The same full key can be present on more than one physical page.
        if key is None:
            return None
        return self.keys.setdefault(key, len(self.keys) + 1)

    def state(self):
        return dict(
            free=[x.block_id for x in self.pool.free_block_queue.get_all_free_blocks()],
            refs={
                x.block_id: x.ref_cnt
                for x in self.pool.blocks
                if x.ref_cnt and not x.is_null
            },
            keys={
                x.block_id: self.label(x.block_hash)
                for x in self.pool.blocks
                if x.block_hash is not None
            },
        )

    def req(self, r):
        return dict(
            n=r.num_tokens,
            p=r.num_computed_tokens,
            flight=r.num_in_flight_tokens,
            status=r.status.name,
            preemptions=r.num_preemptions,
            pages=[x.block_id for x in self.group.req_to_blocks.get(r.request_id, ())],
        )

    def active(self):
        return {k: self.req(r) for k, r in self.s.requests.items()}

    def add(self, name, uid, prompt, count, priority, opts, params):
        self.prompts[name] = prompt["prompt_token_ids"]
        r = self.s.requests[uid]
        assert r.cache_salt == prompt.get("cache_salt")
        self.emit(
            "add",
            name=name,
            uid=uid,
            ids=self.prompts[name],
            salt=r.cache_salt,
            count=count,
            priority=priority,
            options=opts,
            skip=params.skip_reading_prefix_cache,
            cap=r.prefix_cache_hit_limit,
        )

    def schedule(self, call, *a, **kw):
        self.turn += 1
        self.emit(
            "before",
            waiting=[r.request_id for r in self.s.waiting],
            running=[r.request_id for r in self.s.running],
            active=self.active(),
        )
        d = call(*a, **kw)
        c = d.scheduled_cached_reqs
        self.emit(
            "decision",
            counts=dict(d.num_scheduled_tokens),
            new={
                r.req_id: dict(
                    start=r.num_computed_tokens,
                    pages=r.block_ids[0],
                    known=list(r.prefill_token_ids),
                )
                for r in d.scheduled_new_reqs
            },
            delta={
                uid: dict(start=p, pages=b[0] if b else [])
                for uid, p, b in zip(
                    c.req_ids, c.num_computed_tokens, c.new_block_ids, strict=True
                )
            },
            sent_tokens=c.new_token_ids,
            finished=sorted(d.finished_req_ids),
            preempted=sorted(d.preempted_req_ids or []),
            active=self.active(),
            pool=self.state(),
        )
        return d

    def probe(self, call, request):
        n = call(request)
        self.emit(
            "probe",
            uid=request.request_id,
            cap=request.prefix_cache_hit_limit,
            estimate=n,
        )
        return n

    def lookup(self, call, request, *a, **kw):
        blocks, n, boundary = call(request, *a, **kw)
        ids = blocks.get_block_ids()[0]
        self.emit(
            "lookup",
            uid=request.request_id,
            n=request.num_tokens,
            cap=request.prefix_cache_hit_limit,
            hit=n,
            pages=ids,
        )
        return blocks, n, boundary

    def allocate(self, call, request, num_new_tokens, **kw):
        before = self.state()
        req = self.req(request)
        b = kw.get("new_computed_blocks")
        ids = b.get_block_ids()[0] if b is not None else []
        added = call(request, num_new_tokens, **kw)
        self.emit(
            "allocate",
            uid=request.request_id,
            prior=req,
            rows=num_new_tokens,
            hit=ids,
            full=kw.get("full_sequence_must_fit", False),
            reserved=kw.get("reserved_blocks", 0),
            other=kw.get("has_scheduled_reqs", True),
            before=before,
            given=None if added is None else added.get_block_ids()[0],
            after=self.state(),
        )
        return added

    def evict(self, call, block):
        k = self.label(block.block_hash)
        success = call(block)
        self.emit("evict", page=block.block_id, old=k, removed=success)
        return success

    def inputs(self, call, input_batch):
        tables, slots = call(input_batch)
        b = input_batch
        n = b.num_tokens
        starts = b.query_start_loc_np[: b.num_reqs + 1].tolist()
        seq = b.seq_lens[: b.num_reqs].tolist()
        self.batch = b
        self.emit(
            "inputs",
            uids=list(b.req_ids),
            offsets=starts,
            ids=b.input_ids[:n].tolist(),
            pos=b.positions[:n].tolist(),
            take=b.logits_indices.tolist(),
            tables=[
                tables[0][i, : (length + 15) // 16].tolist()
                for i, length in enumerate(seq)
            ],
            slots=slots[0, :n].tolist(),
        )
        return tables, slots

    def sample(self, call, hidden, *a, **kw):
        out = call(hidden, *a, **kw)
        self.emit("sample_logits", rows=hidden.shape[0])
        return out

    def score(self, call, logits_fn, *a, **kw):
        # Read selected teacher-forced scores independently of vLLM's top-k.
        # The supplied scoring cases always have a single sequence in the batch.
        b = self.batch
        cursor = 0

        def measured(hidden):
            nonlocal cursor
            import torch

            logits = logits_fn(hidden)
            (uid,) = b.req_ids
            r = self.s.requests[uid]
            pos = b.positions[cursor : cursor + len(hidden)].tolist()
            cursor += len(hidden)
            rows = [
                (i, p + 1) for i, p in enumerate(pos) if p + 1 < r.num_prompt_tokens
            ]
            targets = [r.prompt_token_ids[j] for _, j in rows]
            values = torch.log_softmax(logits.float(), dim=-1)[
                [i for i, _ in rows], targets
            ].tolist()
            self.emit(
                "prompt_logits",
                uid=uid,
                rows=len(hidden),
                check=[
                    [j, x, v]
                    for (_, j), x, v in zip(rows, targets, values, strict=True)
                ],
            )
            return logits

        return call(measured, *a, **kw)

    def update(self, call, *a, **kw):
        result = call(*a, **kw)
        self.emit("settled", active=self.active(), pool=self.state())
        return result

    def deliver(self, outputs):
        items = []
        for out in outputs:
            lp = out.prompt_logprobs
            tokens = self.prompts[out.request_id]
            scores = (
                []
                if lp is None
                else [
                    [j, tokens[j], v[tokens[j]].logprob]
                    for j, v in enumerate(lp)
                    if v is not None
                ]
            )
            items.append(
                dict(
                    name=out.request_id,
                    done=out.finished,
                    ids=list(out.outputs[0].token_ids),
                    cached=out.num_cached_tokens,
                    scores=scores,
                )
            )
        self.emit("deliver", items=items)

    def end(self):
        self.emit("end", active=self.active(), pool=self.state())
