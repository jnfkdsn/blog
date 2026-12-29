"""Attach only in correctness runs. No hook from this module is used in timing."""

from engine import PROMPTS, active, add


def watch(obj, key, func):
    orig = getattr(obj, key)
    setattr(obj, key, lambda *a, **kw: func(orig, *a, **kw))


class Observer:
    def __init__(self, e, out):
        import torch

        self.e = e
        self.out = out
        self.core = c = e.engine_core.engine_core
        self.scheduler = s = c.scheduler
        self.pool = s.kv_cache_manager.block_pool
        self.runner = r = c.model_executor.driver_worker.model_runner
        (self.pages,) = s.kv_cache_manager.coordinator.single_type_managers
        self.layers = [layer.self_attn.attn for layer in r.get_model().model.layers]
        self.events = []
        self.buffers = {}
        self.names = {}
        self.sequence = {}
        self.number = 0
        self.count = 0
        self.which = None
        watch(s, "schedule", self.plan)
        watch(s, "update_from_output", self.confirm)
        watch(r, "prepare_inputs", self.desc)
        watch(r, "prepare_attn", self.inputs)
        watch(r.model_state, "compute_sample_logits", self.project)
        replay = torch.cuda.CUDAGraph.replay

        def submit(graph):
            self.count += 1
            return replay(graph)

        torch.cuda.CUDAGraph.replay = submit
        self.restore = lambda: setattr(torch.cuda.CUDAGraph, "replay", replay)

    def log(self, event, **fields):
        self.events.append(dict(event=event, **fields))

    def state(self):
        return dict(
            free=self.pool.get_num_free_blocks(),
            refs={
                b.block_id: b.ref_cnt
                for b in self.pool.blocks
                if not b.is_null and b.ref_cnt
            },
            pending=[
                self.sequence[id(d)]
                for _, d, _ in reversed(self.core.batch_queue or [])
            ],
        )

    def new(self, name, ids, length, external=None):
        uid = add(self.e, external or name, ids, length)
        self.names[uid] = name
        self.log(
            "add",
            name=name,
            external=external or name,
            key=uid[len(external or name) :],
            ids=list(ids),
            limit=length,
        )

    def plan(self, call, *a, **kw):
        d = call(*a, **kw)
        self.number += 1
        self.sequence[id(d)] = self.number
        self.count = 0
        self.log(
            "plan",
            number=self.number,
            counts={self.names[k]: n for k, n in d.num_scheduled_tokens.items()},
            retired=sorted(self.names[k] for k in d.finished_req_ids),
            pages={
                self.names[k]: [b.block_id for b in self.pages.req_to_blocks.get(k, ())]
                for k in d.num_scheduled_tokens
            },
            **self.state(),
        )
        return d

    def desc(self, call, decision, state, desc, *a, **kw):
        n = self.number
        assert self.sequence[id(decision)] == n
        self.log(
            "route",
            number=n,
            path=desc.cg_mode.name,
            rows=desc.num_tokens,
            requests=desc.num_reqs,
        )
        return call(decision, state, desc, *a, **kw)

    def inputs(self, call, b):
        tables, writes = call(b)
        m, n = b.num_reqs, b.num_tokens
        names = [self.names[k] for k in b.req_ids]
        self.buffers[self.number] = dict(
            names=names,
            starts=b.query_start_loc_np[: m + 1].tolist(),
            ids=b.input_ids[:n].clone(),
            pos=b.positions[:n].clone(),
            slots=b.idx_mapping[:m].clone(),
            lengths=b.seq_lens[:m].clone(),
            table=tables[0][:m].clone(),
            take=b.logits_indices.clone(),
            writes=writes[0, : b.num_tokens_after_padding].clone(),
        )
        return tables, writes

    def project(self, call, h):
        import torch

        z = call(h)
        row = self.buffers[self.number]
        row.update(replays=self.count, logits=z.detach().clone())
        # Preserve the actual A page, once after filling it and again on reuse.
        if row["names"] in (
            ["A", "B"],
            ["suffix"],
            ["old"],
            ["retry"],
            ["reuse"],
            ["control"],
        ):
            index = row["table"][0, :1].long()
            row["kv"] = torch.stack(
                [l.kv_cache.index_select(0, index)[0] for l in self.layers]
            )
        return z

    def confirm(self, call, d, output, *a, **kw):
        n = self.sequence[id(d)]
        raw = {
            self.names[k]: list(ids)
            for k, ids in zip(output.req_ids, output.sampled_token_ids, strict=True)
        }
        result = call(d, output, *a, **kw)
        send = {
            self.names[o.request_id]: [list(o.new_token_ids), str(o.finish_reason)]
            for item in result.values()
            for o in item.outputs
        }
        self.log("confirm", number=n, raw=raw, sent=send, **self.state())
        return result

    def step(self):
        result = self.e.step()
        self.log(
            "step",
            out=[
                [
                    v.request_id,
                    list(v.outputs[0].token_ids),
                    v.finished,
                    v.num_cached_tokens,
                ]
                for v in result
            ],
            **self.state(),
        )
        return result

    def drain(self):
        for _ in range(32):
            if not active(self.e):
                return
            self.step()
        raise RuntimeError("did not drain")

    def run(self):
        import torch

        A, B = PROMPTS["A"], PROMPTS["B"]
        self.new("A", A, 2)
        self.new("B", B, 1)
        self.drain()
        self.new("suffix", A + [6602], 1)
        self.drain()
        for width in (42, 43):
            self.new("w" + str(width), range(200 * width, 201 * width), 1)
            self.drain()
        self.new("old", list(range(500, 533)), 6, "same")
        self.step()
        self.e.abort_request(["same"])
        self.log("abort", **self.state())
        self.new("retry", list(range(900, 933)), 2, "same")
        self.drain()
        # Force one available page from old to the head, only after quiescence.
        torch.cuda.synchronize()
        assert self.pool.get_num_free_blocks() == self.pool.num_gpu_blocks - 1
        old = next(
            t["pages"]["old"]
            for t in self.events
            if t["event"] == "plan" and "old" in t["pages"]
        )
        queue = self.pool.free_block_queue.get_all_free_blocks()
        k = next(i for i, b in enumerate(queue) if b.block_id == old[0])
        pick = queue[k].block_id
        moved = self.pool.get_new_blocks(k + 1)
        self.pool.free_blocks(moved[-1:] + moved[:-1])
        assert self.pool.free_block_queue.get_all_free_blocks()[0].block_id == pick
        self.log("rotate", count=k + 1, page=pick, old=old, **self.state())
        self.new("reuse", list(range(1200, 1233)), 2)
        self.drain()
        assert (
            next(
                t["pages"]["reuse"][0]
                for t in self.events
                if t["event"] == "plan" and "reuse" in t["pages"]
            )
            == pick
        )
        assert self.e.reset_prefix_cache()
        self.new("control", list(range(1200, 1233)), 2)
        self.drain()
        torch.cuda.synchronize()
        self.restore()
        for n, part in self.buffers.items():
            z = part.pop("logits")
            assert (
                tuple(z.shape) == (len(part["names"]), 151936)
                and torch.isfinite(z).all()
            )

            def save(y, suffix):
                assert y.dtype == torch.bfloat16
                y.contiguous().view(torch.int16).cpu().numpy().tofile(
                    self.out / f"{n}-{suffix}.bf16"
                )

            save(z, "scores")
            if "kv" in part:
                kv = part.pop("kv")
                assert kv.numel() == 28 * 8 * 16 * 256 and torch.isfinite(kv).all()
                save(kv, "page")
            part.update(top=z.argmax(-1))
            items = {
                k: v.tolist() if torch.is_tensor(v) else v for k, v in part.items()
            }
            items["table"] = [
                p[: (l + 15) // 16]
                for p, l in zip(items["table"], items["lengths"], strict=True)
            ]
            self.log("device", number=n, **items)
        self.log("end", **self.state())
        return self.events
