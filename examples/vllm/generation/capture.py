"""Single GPU, fixed token IDs, in-process vLLM 0.36.0. Observations affect timing."""

import argparse
import json
import os
from pathlib import Path
import time

os.environ.update(
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_DO_NOT_TRACK="1",
    HF_HUB_OFFLINE="1",
    VLLM_NO_USAGE_STATS="1",
    VLLM_HOST_IP="127.0.0.1",
)
import numpy as np
import torch
import vllm
from vllm import LLMEngine, EngineArgs, SamplingParams
from vllm.sampling_params import StructuredOutputsParams, RequestOutputKind
from vllm.renderers.inputs.preprocess import parse_model_prompt


def hook(obj, name, observe):
    original = getattr(obj, name)
    setattr(obj, name, lambda *a, **kw: observe(original, *a, **kw))


def digits(s):
    return [15 + int(i) for i in s]


def counters(req):
    return dict(
        known=req.num_tokens,
        computed=req.num_computed_tokens,
        pending=req.num_output_placeholders,
        flight=req.num_in_flight_tokens,
        steps=req.num_output_placeholder_steps,
    )


def allowed(row):
    enabled = np.unpackbits(row.view(np.uint8), bitorder="little")
    return "*" if enabled.all() else np.flatnonzero(enabled).tolist()


class Trace:
    def __init__(self, engine):
        self.engine = engine
        self.core = engine.engine_core.engine_core
        self.s = self.core.scheduler
        self.m = self.s.kv_cache_manager
        self.r = self.core.model_executor.driver_worker.model_runner
        self.labels, self.records, self.events = {}, {}, []
        self.inputs = {}
        self.active = None
        self.info = dict(
            version=vllm.__version__,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(),
            runner=type(self.r).__module__,
            scheduler=type(self.s).__name__,
            proposer=type(self.r.speculator).__name__,
            pool=self.m.block_pool.num_gpu_blocks,
        )
        hook(self.s, "schedule", self.plan)
        hook(self.s, "get_grammar_bitmask", self.masks)
        hook(self.s, "update_from_output", self.confirm)
        hook(self.m, "cache_blocks", self.publish)
        hook(self.m, "free", self.free)
        hook(self.m, "get_computed_blocks", self.lookup)
        hook(self.r, "prepare_attn", self.layout)
        hook(self.r, "postprocess_sampled", self.post)
        hook(self.r.model_state, "compute_sample_logits", self.logits)
        if self.r.structured_outputs_worker:
            hook(self.r.structured_outputs_worker, "apply_grammar_bitmask", self.apply)
        if self.r.speculator:
            hook(self.r.speculator, "propose", self.propose)

    def names(self, d):
        return {self.labels[u]: v for u, v in d.items()}

    def snapshot(self):
        return self.names({u: counters(r) for u, r in self.s.requests.items()})

    def plan(self, call, *args, **kwargs):
        d = call(*args, **kwargs)
        self.active = len(self.records) + 1
        self.records[self.active] = row = dict(
            counts=self.names(d.num_scheduled_tokens),
            scheduled=self.names(
                {u: list(v) for u, v in d.scheduled_spec_decode_tokens.items()}
            ),
            wait=d.pending_structured_output_tokens,
            plan=self.snapshot(),
            retired=sorted(self.labels[u] for u in d.finished_req_ids),
        )
        d._study_number = self.active
        self.events.append(["plan", self.active])
        return d

    def masks(self, call, d):
        n = d._study_number
        out = call(d)
        if out is not None:
            self.events.append(["mask", n])
            names = out.structured_output_request_ids
            self.records[n]["mask"] = dict(
                names=[self.labels[u] for u in names],
                history=self.names(
                    {u: list(self.s.requests[u].output_token_ids) for u in names}
                ),
                drafts=self.names(
                    {u: list(v) for u, v in d.scheduled_spec_decode_tokens.items()}
                ),
                allowed=[allowed(v) for v in out.grammar_bitmask],
            )
        return out

    def layout(self, call, b):
        tables, writes = call(b)
        count = b.num_reqs
        t = b.num_tokens
        self.events.append(["forward", self.active])
        self.records[self.active]["device"] = dict(
            names=[self.labels[u] for u in b.req_ids],
            starts=b.query_start_loc_np[: count + 1].tolist(),
            slots=b.idx_mapping[:count].clone(),
            ids=b.input_ids[:t].clone(),
            positions=b.positions[:t].clone(),
            writes=writes[0, :t].clone(),
            cu=b.cu_num_logits[: count + 1].clone(),
            take=b.logits_indices.clone(),
            tables=tables[0][:count].clone(),
        )
        return tables, writes

    def logits(self, call, hidden):
        z = call(hidden)
        self.records[self.active]["device"]["unmasked"] = z.argmax(-1).clone()
        if "Germany" in self.inputs:
            prob = z.float().softmax(-1)
            row = self.records[self.active]["device"]
            row["period_prob"] = prob[:, 13].clone()
            row["country_tv"] = 0.5 * (prob[1] - prob[0]).abs().sum()
        if "Paris" in self.inputs:
            # Keep the whole unmasked softmax on the device only for the
            # two histories; emit a few columns and their TV distance.
            prob = z.float().softmax(-1)
            row = self.records[self.active]["device"]
            row["period_prob"] = prob[:, 13].clone()
            if self.active == 2 and z.size(0) == 3:
                self.trial = prob[-1].clone()
            if self.active == 3 and hasattr(self, "trial"):
                row["tv_after_country"] = 0.5 * (prob[0] - self.trial).abs().sum()
        return z

    def apply(self, call, logits, b, *args, **kw):
        before = logits.clone()
        result = call(logits, b, *args, **kw)
        # Compare all columns, not only argmax. Leave synchronization to result().
        finite = torch.isfinite(logits)
        self.records[self.active]["device"].update(
            kept=finite.sum(-1),
            masked=logits.argmax(-1),
            support=finite,
            intact=(
                torch.isfinite(before)
                & torch.where(finite, logits == before, torch.isneginf(logits))
            ).all(-1),
        )
        return result

    def post(self, call, idx, tokens, valid, rejected, *args, **kw):
        self.events.append(["sample", self.active])
        call(idx, tokens, valid, rejected, *args, **kw)
        d = self.records[self.active]["device"]
        i = idx.long()
        state = self.r.req_states
        d.update(
            sampled=tokens.clone(),
            valid=valid.clone(),
            rejected=rejected.clone(),
            after=state.num_computed_tokens.gpu[i].clone(),
            last=state.last_sampled_tokens[i, 0].clone(),
        )

    def propose(self, call, *args, **kw):
        z = call(*args, **kw)
        self.records[self.active]["device"]["proposed"] = z.clone()
        return z

    def free(self, call, r, *args, **kw):
        ids = list(self.m.get_block_ids(r.request_id)[0])
        result = call(r, *args, **kw)
        self.events.append(
            [
                "free",
                self.labels[r.request_id],
                ids,
                self.m.block_pool.get_num_free_blocks(),
            ]
        )
        return result

    def lookup(self, call, r, *args, **kw):
        out = call(r, *args, **kw)
        blocks, hit, _ = out
        self.events.append(
            ["lookup", self.labels[r.request_id], hit, blocks.get_block_ids()[0]]
        )
        return out

    def publish(self, call, r, count, *args, **kw):
        out = call(r, count, *args, **kw)
        self.records[self.confirming].setdefault("publish", {})[
            self.labels[r.request_id]
        ] = dict(
            limit=int(count),
            state=counters(r),
            blocks=list(self.m.get_block_ids(r.request_id)[0]),
        )
        return out

    def confirm(self, call, d, output, *args, **kw):
        n = self.confirming = d._study_number
        row = self.records[n]
        row["raw"] = self.names(
            {
                u: list(v)
                for u, v in zip(output.req_ids, output.sampled_token_ids, strict=True)
            }
        )
        row["before"] = self.snapshot()
        result = call(d, output, *args, **kw)
        row["sent"] = self.names(
            {
                o.request_id: [list(o.new_token_ids), str(o.finish_reason)]
                for packet in result.values()
                for o in packet.outputs
            }
        )
        row["confirmed"] = self.snapshot()
        self.events.append(["confirm", n])
        return result

    def add(self, name, ids, limit, regex=None, stop=None):
        model = self.engine.vllm_config.model_config
        msg = parse_model_prompt(model, dict(prompt_token_ids=ids))
        (prompt,) = self.engine.renderer.render_cmpl(
            [msg], self.engine.renderer.default_cmpl_tok_params
        )
        params = SamplingParams(
            temperature=0,
            ignore_eos=False,
            max_tokens=limit,
            output_kind=RequestOutputKind.DELTA,
            stop_token_ids=stop,
            structured_outputs=StructuredOutputsParams(regex=regex) if regex else None,
        )
        uid = self.engine.add_request(name, prompt, params)
        self.labels[uid] = name
        self.inputs[name] = dict(ids=ids, regex=regex, limit=limit, stop=stop or [])

    def drain(self):
        # Submit a group together after its grammar futures resolve. The actual
        # scheduling, overlap, masking and confirmation still belong to vLLM.
        start = time.monotonic()
        while any(
            r.structured_output_request
            and not r.structured_output_request.is_grammar_ready
            for r in self.s.requests.values()
        ):
            if time.monotonic() - start > 120:
                raise RuntimeError("grammar timeout")
            time.sleep(0.005)
        for _ in range(80):
            if not (
                self.engine.has_unfinished_requests()
                or self.s.has_requests()
                or self.core.batch_queue
                or self.core.deferred_step
            ):
                return
            for o in self.engine.step():
                self.events.append(
                    [
                        "return",
                        o.request_id,
                        list(o.outputs[0].token_ids),
                        o.finished,
                        o.num_cached_tokens,
                    ]
                )
        raise RuntimeError("did not drain")

    def result(self):
        torch.cuda.synchronize()
        for row in self.records.values():
            if "device" not in row:
                continue
            d = row["device"]
            if "support" in d:
                support = d["support"].cpu().numpy()
                d["support"] = [
                    "*" if row.all() else np.flatnonzero(row).tolist()
                    for row in support
                ]
            for k, v in d.items():
                if torch.is_tensor(v):
                    d[k] = v.tolist()
            d["sampled"] = [
                v[:n] for v, n in zip(d["sampled"], d["valid"], strict=True)
            ]
            for i, end in enumerate(d["starts"][1:]):
                d["tables"][i] = d["tables"][i][: 1 + d["positions"][end - 1] // 16]
        return dict(
            info=self.info,
            inputs=self.inputs,
            events=self.events,
            steps=list(self.records.values()),
            free=self.m.block_pool.get_num_free_blocks(),
        )


def run(t, case):
    if case == "histories":
        ids = t.engine.renderer.tokenizer.encode(
            "Berlin is the capital of Germany. Paris is the", add_special_tokens=False
        )
        for label, country in (("Germany", 9856), ("France", 9625)):
            t.add(label, ids + [6722, 315, country], 1, r"\.")
        t.drain()
        return
    if case in ("cities", "direct", "forced"):
        text = "Berlin is the capital of Germany. Paris is the"
        tok = t.engine.renderer.tokenizer
        ids = tok.encode(text, add_special_tokens=False)
        t.add(
            "Paris",
            ids,
            4,
            (
                r" capital of Germany\."
                if case == "forced"
                else r" capital of (Germany|France)\."
            ),
        )
        t.drain()
        seen = set(ids)
        for row in t.records.values():
            seen.update(row.get("raw", {}).get("Paris", []))
            for allowed_ids in row.get("mask", {}).get("allowed", []):
                if isinstance(allowed_ids, list):
                    seen.update(allowed_ids)
        t.inputs["Paris"].update(
            text=text, pieces={i: tok.decode([i]) for i in sorted(seen)}
        )
        return
    if case == "mixed":
        t.add("word", digits("87771056"), 2, "(cat|car)")
        t.add("free", digits("45"), 2)
        t.add("number", digits("1220"), 2, "897")
        t.drain()
        return
    for name, pattern, length in (
        ("A", "0123", 14),
        ("B", "0128", 16),
        ("C", "0193", 15),
    ):
        prompt = digits(pattern + "7" * (length - 5) + "0")
        grammar = "123456789"
        if case == "branch":
            grammar = "1[29]3456789"
        if case == "open":
            grammar = "1[0-9]+"
        if name == "A":
            if case in ("stop", "repeat"):
                prompt = digits("30123012301230")
                grammar = None
            probe = prompt + digits("123")
        t.add(
            name,
            prompt,
            2 if name == "A" and case == "limit" else 7,
            grammar,
            stop=digits("2") if name == "A" and case in ("stop", "conflict") else None,
        )
    t.drain()
    if case in ("conflict", "async", "sync", "plain", "stop", "limit", "repeat"):
        t.add("probe", probe, 1, "4")
        t.drain()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=[
            "plain",
            "cities",
            "direct",
            "forced",
            "histories",
            "mixed",
            "sync",
            "async",
            "branch",
            "conflict",
            "limit",
            "stop",
            "open",
            "repeat",
        ],
    )
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runs/generation",
    )
    a = parser.parse_args()
    assert vllm.__version__ == "0.36.0" and torch.cuda.is_available()
    opts = dict(
        max_model_len=192,
        max_num_batched_tokens=192,
        max_num_seqs=4,
        block_size=16,
        kv_cache_memory_bytes=64 * 2**20,
        dtype="bfloat16",
        seed=17,
        gpu_memory_utilization=0.55,
        enable_prefix_caching=True,
        disable_log_stats=True,
        enforce_eager=True,
        enable_chunked_prefill=True,
        async_scheduling=a.case != "sync",
        structured_outputs_config={"backend": "xgrammar"},
    )
    if a.case not in ("mixed", "plain", "direct", "forced", "histories"):
        opts["speculative_config"] = dict(
            method="ngram_gpu",
            num_speculative_tokens=2,
            prompt_lookup_min=2,
            prompt_lookup_max=3,
        )
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / (a.case + ".json")
    if path.exists():
        parser.error("use a fresh directory")
    engine = LLMEngine.from_engine_args(
        EngineArgs(model=str(a.model.resolve()), **opts)
    )
    try:
        trace = Trace(engine)
        run(trace, a.case)
        data = trace.result()
        data["options"] = opts
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
