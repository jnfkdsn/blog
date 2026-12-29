"""One offline engine per invocation. The hooks change timing. Never benchmark this run."""

import argparse
import json
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "schedule"))
from capture import configure  # noqa: E402
from observe import wrap  # noqa: E402

PROMPTS = json.loads((BASE / "entry/prompts.json").read_text())
CASES = (
    "serial",
    "pair",
    "duo",
    "deep",
    "pace",
    "chunk",
    "cancel",
    "reset",
    "reuse",
    "pressure",
    "enough",
    "early",
    "limit",
    "grammar",
    "alternate",
)


def fields(r):
    return dict(
        status=r.status.name,
        known=r.num_tokens,
        outputs=r.num_output_tokens,
        computed=r.num_computed_tokens,
        flight=r.num_in_flight_tokens,
        reserve=r.num_output_placeholders,
        steps=r.num_output_placeholder_steps,
        stale=r.num_stale_output_tokens,
        drop=r.drop_stale_output,
        chunk=r.is_prefill_chunk,
    )


class Trace:
    """Ordinary requests, one worker, no speculation, model runner V2."""

    def __init__(self, engine, mode, opts):
        self.mode = mode
        self.engine = engine
        self.core = c = engine.engine_core.engine_core
        self.s = s = c.scheduler
        self.r = r = c.model_executor.driver_worker.model_runner
        self.seq = 0
        self.events = []
        self.ids = {}
        self.saved = {}
        self.labels = {}
        self.log(
            "init",
            case=mode,
            version="0.36.0",
            options=opts,
            capacity=c.batch_queue_size,
            scheduler=type(s).__name__,
            step=c.step_fn.__name__,
            runner=type(r).__module__,
            deferred_free=s.defer_block_free,
            pool=s.kv_cache_manager.block_pool.num_gpu_blocks,
        )
        wrap(s, "schedule", self.plan)
        if mode == "alternate":
            wrap(s, "get_grammar_bitmask", self.mask)
        wrap(s, "_preempt_request", self.preempt)
        wrap(c.model_executor, "execute_model", self.execute)
        wrap(c.model_executor, "sample_tokens", self.sample)
        wrap(r, "prepare_attn", self.inputs)
        wrap(r, "postprocess_sampled", self.post)
        wrap(s, "update_from_output", self.confirm)

    def log(self, event, **data):
        self.events.append(dict(i=len(self.events), event=event, **data))

    def reqs(self):
        return {self.labels[u]: fields(r) for u, r in self.s.requests.items()}

    def slots(self):
        return {
            self.labels[u]: slot
            for u, slot in self.r.req_states.req_id_to_index.items()
        }

    def host(self):
        c = self.core
        return dict(
            requests=self.reqs(),
            slots=self.slots(),
            subscriptions=sorted(
                self.labels[u] for u in self.engine.output_processor.request_states
            ),
            free=self.s.kv_cache_manager.block_pool.get_num_free_blocks(),
            queue=[self.ids[id(d)] for _, d, _ in reversed(c.batch_queue or [])],
            deferred=None
            if c.deferred_step is None
            else self.ids[id(c.deferred_step[0])],
        )

    def plan(self, call, *a, **kw):
        self.seq += 1
        d = call(*a, **kw)
        self.ids[id(d)] = self.seq
        self.log(
            "schedule",
            seq=self.seq,
            counts={self.labels[u]: n for u, n in d.num_scheduled_tokens.items()},
            retired=sorted(self.labels[u] for u in d.finished_req_ids),
            preempted=sorted(self.labels[u] for u in d.preempted_req_ids or ()),
            grammar_wait=d.pending_structured_output_tokens,
            **self.host(),
        )
        return d

    def preempt(self, call, r, *a, **kw):
        before = fields(r)
        call(r, *a, **kw)
        self.log(
            "preempt", name=self.labels[r.request_id], before=before, after=fields(r)
        )

    def mask(self, call, d):
        import numpy as np

        result = call(d)
        if result is not None:
            (uid,) = result.structured_output_request_ids
            (words,) = result.grammar_bitmask
            # This probe uses little-endian int32 and a single request, no drafts.
            choices = np.flatnonzero(
                np.unpackbits(words.view(np.uint8), bitorder="little")
            )
            self.log(
                "mask",
                seq=self.ids[id(d)],
                allowed=choices.tolist(),
                prefix=list(self.s.requests[uid].output_token_ids),
            )
        return result

    def inspect(self):
        if self.mode != "duo":
            return {}
        (group,) = self.s.kv_cache_manager.coordinator.single_type_managers
        held = self.r.execute_model_state
        return dict(
            held=[]
            if held is None
            else [self.labels[u] for u in held.input_batch.req_ids],
            pages={
                self.labels[u]: [b.block_id for b in group.req_to_blocks.get(u, ())]
                for u in self.s.requests
            },
        )

    def execute(self, call, d, *a, **kw):
        self.executing = self.ids[id(d)]
        f = call(d, *a, **kw)
        self.log(
            "execute",
            seq=self.executing,
            slots=self.slots(),
            future=type(f).__name__,
            **self.inspect(),
        )
        return f

    def inputs(self, call, b):
        tables, writes = call(b)
        n, m = b.num_tokens, b.num_reqs
        row_names = [self.labels[u] for u in b.req_ids]
        # Save device tensors on their producing stream. No .item() or .tolist()
        # on CUDA during scheduling. Each copy is independent of the next batch.
        self.saved[self.executing] = dict(
            names=row_names,
            offsets=b.query_start_loc_np[: m + 1].tolist(),
            ids=b.input_ids[:n].clone(),
            positions=b.positions[:n].clone(),
            slots=b.idx_mapping[:m].clone(),
            writes=writes[0, :n].clone(),
        )
        return tables, writes

    def post(self, call, idx, sampled, valid, rejected, *a, **kw):
        import torch

        call(idx, sampled, valid, rejected, *a, **kw)
        part = self.saved[self.executing]
        idx = idx[: len(part["names"])].long()
        state = self.r.req_states
        complete = torch.cuda.Event()
        part.update(
            candidate=sampled[: len(idx), 0].clone(),
            valid=valid[: len(idx)].clone(),
            position_after=state.num_computed_tokens.gpu[idx].clone(),
            last=state.last_sampled_tokens[idx, 0].clone(),
            complete=complete,
        )
        complete.record()

    def sample(self, call, *a, **kw):
        seq = self.executing
        f = call(*a, **kw)
        if not hasattr(f, "async_output"):
            self.log("sample", seq=seq, future=type(f).__name__)
            return f
        event = f.async_output.copy_event
        self.log(
            "sample",
            seq=seq,
            future=type(f).__name__,
            done=f.done(),
            copy_ready=event.query(),
            main_ready=self.saved[seq]["complete"].query(),
            **self.inspect(),
        )
        wrap(
            f,
            "result",
            lambda result, *args, **kwargs: self.result(
                seq, result, event, *args, **kwargs
            ),
        )
        return f

    def result(self, seq, call, event, *a, **kw):
        before = event.query()
        result = call(*a, **kw)
        self.log(
            "read",
            seq=seq,
            copy_before=before,
            copy_after=event.query(),
            main_ready=self.saved[seq]["complete"].query(),
            **self.inspect(),
        )
        return result

    def confirm(self, call, d, output, *a, **kw):
        seq = self.ids.pop(id(d))
        tokens = {
            self.labels[u]: list(ids)
            for u, ids in zip(output.req_ids, output.sampled_token_ids, strict=True)
        }
        before = self.reqs()
        result = call(d, output, *a, **kw)
        sent = {
            self.labels[o.request_id]: [list(o.new_token_ids), str(o.finish_reason)]
            for packet in result.values()
            for o in packet.outputs
        }
        self.log(
            "confirm", seq=seq, before=before, sampled=tokens, sent=sent, **self.host()
        )
        return result

    def step(self):
        if self.seq > 80:
            raise RuntimeError("No bounded progress")
        begin = len(self.events)
        outputs = self.engine.step()
        delivered = [
            [o.request_id, list(o.outputs[0].token_ids), o.finished] for o in outputs
        ]
        self.log("step", start=begin, delivered=delivered, **self.host())

    def drain(self):
        for _ in range(80):
            if not (
                self.engine.has_unfinished_requests()
                or self.s.has_requests()
                or self.core.batch_queue
                or self.core.deferred_step
            ):
                return
            self.step()
            if (
                self.mode in ("alternate", "grammar")
                and self.seq >= 24
                and not self.saved
            ):
                import time

                time.sleep(0.02)
        raise RuntimeError("Did not drain")

    def finish(self, fp):
        import torch

        torch.cuda.synchronize()
        for seq, part in self.saved.items():
            assert part.pop("complete").query()
            self.log(
                "device",
                seq=seq,
                **{k: v.tolist() if torch.is_tensor(v) else v for k, v in part.items()},
            )
        self.log("end", **self.host())
        for e in self.events:
            print(json.dumps(e, ensure_ascii=False, separators=(",", ":")), file=fp)


def play(t, mode):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.renderers.inputs.preprocess import parse_model_prompt

    def add(label, ids, n, external=None, **extra):
        external = external or label
        ids = list(ids)
        x = parse_model_prompt(
            t.engine.vllm_config.model_config, dict(prompt_token_ids=ids)
        )
        (p,) = t.engine.renderer.render_cmpl(
            [x], t.engine.renderer.default_cmpl_tok_params
        )
        params = SamplingParams(
            temperature=0,
            max_tokens=n,
            ignore_eos=True,
            output_kind=RequestOutputKind.DELTA,
            **extra,
        )
        uid = t.engine.add_request(external, p, params)
        t.labels[uid] = label
        t.log(
            "add",
            name=label,
            external=external,
            uid=uid,
            ids=ids,
            limit=n,
            interval=params.stream_interval or 1,
            stop=params.stop_token_ids,
            **t.host(),
        )

    def abort(label):
        t.engine.abort_request(["same"])
        t.log("abort", name=label, **t.host())

    if mode in ("pressure", "enough"):
        add("P", range(300, 428), 4)
        add("Q", range(500, 628), 4)
    elif mode == "duo":
        add("A", PROMPTS["A"], 2)
        add("B", PROMPTS["B"], 1)
    elif mode == "cancel":
        add("waiting", PROMPTS["C"], 3, "same")
        abort("waiting")
        add("old", PROMPTS["A"], 5, "same")
        t.step()
        abort("old")
        add("retry", PROMPTS["C"], 3, "same")
        t.drain()
        abort("retry")
    elif mode == "reuse":
        add("old", PROMPTS["A"] * 9, 4, "same")
        t.step()
        abort("old")
        add("retry", range(500, 644), 3, "same")
        t.drain()
        add("control", range(500, 644), 3)
    elif mode == "reset":
        add("A", PROMPTS["A"], 3)
        t.step()
        ok = t.engine.reset_prefix_cache(reset_running_requests=True)
        t.log("reset", success=ok, **t.host())
    elif mode == "early":
        add("A", PROMPTS["A"], 5, stop_token_ids=[6602])
    elif mode == "chunk":
        add("B", range(500, 555), 2)
    elif mode in ("grammar", "alternate"):
        from vllm.sampling_params import StructuredOutputsParams

        add(
            "G",
            PROMPTS["C"],
            4,
            structured_outputs=StructuredOutputsParams(
                regex="[0-9]{4}" if mode == "grammar" else "9X8Y"
            ),
        )
    else:
        add(
            "A",
            PROMPTS["A"],
            1 if mode == "limit" else 5,
            stream_interval=3 if mode == "pace" else 1,
        )
    t.drain()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, default=BASE / "runs/overlap")
    a = p.parse_args()
    os.environ.update(
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
    )
    import vllm

    if vllm.__version__ != "0.36.0":
        p.error("Use vLLM 0.36.0")
    opts = configure("extra" if a.case == "enough" else "pressure")
    opts.update(
        async_scheduling=a.case != "serial",
        async_scheduling_depth=3 if a.case == "deep" else 2,
    )
    if a.case == "reuse":
        opts["enable_prefix_caching"] = False
    if a.case == "chunk":
        opts["max_num_batched_tokens"] = 32
    a.out.mkdir(exist_ok=True, parents=True)
    with (a.out / (a.case + ".txt")).open("x") as fp:
        engine = vllm.LLMEngine.from_engine_args(
            vllm.EngineArgs(model=str(a.model.resolve(strict=True)), **opts)
        )
        try:
            t = Trace(engine, a.case, opts)
            play(t, a.case)
            t.finish(fp)
        finally:
            engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
