"""Three execution paths. Profile and inspect in separate runs, outside timed pairs."""

import argparse
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

from runner import add, make, close, save, torch, out, json, Path, perf_counter_ns
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
from vllm.v1.worker.gpu_model_runner import GPUModelRunner as Runner
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM as Model
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl as Attention
from vllm.forward_context import get_forward_context

tokens = json.loads((Path(__file__).resolve().parents[1] / "results/model.json").read_text())[
    "tokens"
]
prompt = dict(A=tokens["A"] + [11], B=tokens["B"], C=tokens["C"])
mark = torch.profiler.record_function


def submit(engine, i):
    if i == 0:
        add(engine, "A", prompt["A"], 2)
        add(engine, "B", prompt["B"], 1)
    else:
        add(engine, "C", prompt["C"], 1)


def reply(outputs):
    return {r.request_id: list(r.outputs[0].token_ids) for r in outputs}


def pair(engine):
    answer = []
    for i in (0, 1):
        submit(engine, i)
        answer.append(reply(engine.step()))
    assert not engine.has_unfinished_requests()
    return answer


def inspect(engine):
    # These extra reads induce synchronization. Do not time or profile this pass.
    prepare, forward, attn, head = (
        Runner._prepare_inputs,
        Runner._model_forward,
        Attention.forward,
        Model.compute_logits,
    )
    rows = []
    tensors = []

    def layout(self, sched, *a, **kw):
        result = prepare(self, sched, *a, **kw)
        n = sched.total_num_scheduled_tokens
        names = list(self.input_batch.req_ids[: self.input_batch.num_reqs])
        rows.append(
            dict(
                order=names,
                scheduled=dict(sched.num_scheduled_tokens),
                n=n,
                take=result[0].tolist(),
                ids=self.input_ids.gpu[:n].tolist(),
                positions=self.positions.gpu[:n].tolist(),
                layers=0,
            )
        )
        tensors.append(dict(kv=[]))
        return result

    def body(self, *a, **kw):
        ctx = get_forward_context()
        result = forward(self, *a, **kw)
        rows[-1].update(mode=ctx.cudagraph_runtime_mode.name, body=list(result.shape))
        tensors[-1]["hidden"] = result[: rows[-1]["n"]].clone()
        return result

    def attention(self, layer, query, key, value, kv_cache, attn_metadata, *a, **kw):
        m = attn_metadata
        result = attn(self, layer, query, key, value, kv_cache, m, *a, **kw)
        r = rows[-1]
        if r["layers"] == 0:
            r.update(
                starts=m.query_start_loc.tolist(),
                lengths=m.seq_lens.tolist(),
                slots=m.slot_mapping.tolist(),
                max_q=m.max_query_len,
                max_k=m.max_seq_len,
                query=list(query.shape),
                actual=m.num_actual_tokens,
                tables=[
                    t[: (n + 15) // 16] for t, n in zip(m.block_table.tolist(), m.seq_lens.tolist())
                ],
                plan=None if m.scheduler_metadata is None else list(m.scheduler_metadata.shape),
                cascade=m.use_cascade,
                cache=list(kv_cache.shape),
            )
        r["layers"] += 1
        # Keep the entire valid prefix by request, not unused slots or physical page numbers.
        planes = [
            kv_cache[:, table].flatten(1, 2)[:, :n]
            for table, n in zip(r["tables"], r["lengths"], strict=True)
        ]
        tensors[-1]["kv"].append(torch.cat(planes, dim=1))
        return result

    def project(self, hidden_states, *a, **kw):
        logits = head(self, hidden_states, *a, **kw)
        r = rows[-1]
        assert torch.equal(tensors[-1]["hidden"][r["take"]], hidden_states)
        r.update(
            project=list(hidden_states.shape),
            output=list(logits.shape),
            greedy=logits.argmax(-1).tolist(),
        )
        tensors[-1]["logits"] = logits.clone()
        return logits

    with (
        patch.object(Runner, "_prepare_inputs", layout),
        patch.object(Runner, "_model_forward", body),
        patch.object(Attention, "forward", attention),
        patch.object(Model, "compute_logits", project),
    ):
        outputs = pair(engine)
    for r, t, v in zip(rows, tensors, outputs, strict=True):
        r["answer"] = v
        assert len(t["kv"]) == 28 and r["greedy"] == [v[n][-1] for n in r["order"]]
        assert r["n"] == r["actual"] and r["take"] == [e - 1 for e in r["starts"][1:]]
        t["kv"] = torch.stack(t["kv"])
        for name in t:
            t[name] = t[name].cpu()
    assert torch.equal(tensors[0]["kv"][:, :, :16], tensors[1]["kv"][:, :, :16])
    return rows, tensors


def trace(engine, name):
    # Labels on the host. Correlate device activities by launch identifiers.
    log = []

    def wrap(f, label):
        @wraps(f)
        def call(*a, **kw):
            with mark("course/" + label):
                return f(*a, **kw)

        return call

    with ExitStack() as stack:
        for cls, f, label in (
            (Runner, "_prepare_inputs", "pack"),
            (Runner, "_model_forward", "body"),
            (Attention, "forward", "attention"),
            (Model, "compute_logits", "vocab"),
            (Runner, "_sample", "sample"),
        ):
            stack.enter_context(patch.object(cls, f, wrap(getattr(cls, f), label)))
        for i in (0, 1):
            submit(engine, i)
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                outputs = engine.step()
                torch.cuda.synchronize()
            path = out / f"{name}-{i}.trace"
            prof.export_chrome_trace(str(path))
            log.append(reply(outputs))
    return log


def compare(t, ref):
    def delta(x, y):
        return dict(changed=int((x != y).sum()), max=float((x.float() - y.float()).abs().max()))

    answers = []
    for a, b in zip(t, ref, strict=True):
        result = {k: delta(a[k], b[k]) for k in a}
        p, q = (v["logits"].double().softmax(-1) for v in (a, b))
        result["tv"] = ((p - q).abs().sum(-1) / 2).tolist()
        result["kv_layers"] = [
            i for i, (x, y) in enumerate(zip(a["kv"], b["kv"])) if not torch.equal(x, y)
        ]
        answers.append(result)
    return answers


def dispatch_off(self, desc, *args, **kwargs):
    return CUDAGraphMode.NONE, desc


def main(eager):
    engine, info = make(False, [1, 2, 4, 8, 16, 32, 64] if not eager else [], compiled=not eager)
    try:
        result = dict(env=info, prompts=prompt)
        expected = pair(engine)
        print("first", expected, flush=True)
        modes = {"eager": False} if eager else {"replay": False, "ordinary": True}
        for name, off in modes.items():
            with ExitStack() as stack:
                if off:
                    stack.enter_context(patch.object(CudagraphDispatcher, "dispatch", dispatch_off))
                if pair(engine) != expected:
                    raise RuntimeError(f"{name} warm-up changed the answers")
                rows, t = inspect(engine)
                print(name, rows, flush=True)
                result[name] = rows
                torch.save(t, out / (name + ".pt"))
                if trace(engine, name) != expected:
                    raise RuntimeError(f"{name} returned different answers during profiling")
                if name == "replay":
                    ref = t
                if off:
                    result["replay_difference"] = compare(t, ref)
                    assert all(
                        not r["kv_layers"] and not r["logits"]["changed"]
                        for r in result["replay_difference"]
                    )
        if not eager:
            timings = []
            dispatch = CudagraphDispatcher.dispatch
            try:
                for j in range(20):
                    record = {}
                    for name in ["ordinary", "replay"] if j % 2 else ["replay", "ordinary"]:
                        CudagraphDispatcher.dispatch = (
                            dispatch if name == "replay" else dispatch_off
                        )
                        times = []
                        for i in (0, 1):
                            submit(engine, i)
                            torch.cuda.synchronize()
                            start = perf_counter_ns()
                            outputs = engine.step()
                            torch.cuda.synchronize()
                            times.append((perf_counter_ns() - start) / 1e6)
                            assert reply(outputs) == expected[i]
                        record[name] = times
                    timings.append(record)
            finally:
                CudagraphDispatcher.dispatch = dispatch
            result["timings"] = timings
        save("eager" if eager else "steps", result)
    finally:
        close(engine)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eager", action="store_true")
    main(ap.parse_args().eager)
