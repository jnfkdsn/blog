"""Use separate processes for the timeline, pressure diagnosis and clean timing."""

import time
import random
from engine import PROMPTS, active, add, memory


def batch(e, case):
    if not e.reset_prefix_cache():
        raise RuntimeError("busy engine")
    if case == "pair":
        requests = [("A", PROMPTS["A"], 2), ("B", PROMPTS["B"], 1)]
    elif case == "burst":
        requests = [
            (str(i), list(range(i * 1000 + 400, i * 1000 + 1104)), 48) for i in range(4)
        ]
    else:
        width = int(case)
        requests = [(case, list(range(200 * width, 201 * width)), 1)]
    return {add(e, name, tokens, n): name for name, tokens, n in requests}


def drain(e):
    import torch

    start = time.perf_counter_ns()
    first = {}
    last = {}
    tokens = {}
    for i in range(500):
        if not active(e):
            break
        result = e.step()
        now = time.perf_counter_ns() - start
        for o in result:
            key = o.request_id
            token = o.outputs[0].token_ids
            if token:
                first.setdefault(key, now)
                tokens.setdefault(key, []).extend(token)
            if o.finished:
                last[key] = now
    else:
        raise RuntimeError("did not drain")
    torch.cuda.synchronize()
    done = time.perf_counter_ns() - start
    assert set(first) == set(last)
    return dict(first=first, finish=last, drain=done, tokens=tokens)


def run_round(e, case):
    import torch

    names = batch(e, case)
    torch.cuda.synchronize()
    result = drain(e)
    assert set(names.values()) == set(result["finish"])
    for key, tokens in result["tokens"].items():
        assert len(tokens) == (48 if case == "burst" else (2 if key == "A" else 1))
    return result


def timing(e, data, cases, repeat):
    # Each condition has its own process, with no observation hooks.
    order = random.Random(37)
    samples = {case: [] for case in cases}
    for _ in range(3):
        for key in cases:
            run_round(e, key)
    for i in range(repeat):
        for key in order.sample(cases, len(cases)):
            x = run_round(e, key)
            samples[key].append(x)
    data["times_ns"] = samples


def pressure(e, data, outdir):
    import torch
    from observe import watch

    s = e.engine_core.engine_core.scheduler
    pool = s.kv_cache_manager.block_pool
    requests = batch(e, "burst")
    rows = []
    failures = []
    victims = []
    hits = []
    probe = {}
    saved = {}
    runner = e.engine_core.engine_core.model_executor.driver_worker.model_runner
    replay = torch.cuda.CUDAGraph.replay
    count = 0

    def before(call, decision, state, desc, *a, **kw):
        nonlocal count
        count = 0
        n = decision.total_num_scheduled_tokens
        if 33 <= n <= 42 or 65 <= n <= 85:
            probe[len(rows) - 1] = dict(
                rows=n, path=desc.cg_mode.name, padded=desc.num_tokens
            )
        return call(decision, state, desc, *a, **kw)

    def attention(call, b):
        i = len(rows) - 1
        if i in probe:
            probe[i]["names"] = [requests[k] for k in b.req_ids]
            saved[i] = [b.positions[b.logits_indices].clone()]
        return call(b)

    def launch(graph):
        nonlocal count
        count += 1
        return replay(graph)

    def project(call, h):
        z = call(h)
        i = len(rows) - 1
        if i in probe:
            probe[i]["replays"] = count
            saved[i].append(z.detach().clone())
        return z

    def lookup(call, request, *a, **kw):
        result = call(request, *a, **kw)
        if request.num_preemptions:
            hits.append(
                dict(
                    batch=len(rows), request=requests[request.request_id], hit=result[1]
                )
            )
        return result

    def schedule(call, *args, **kwargs):
        out = call(*args, **kwargs)
        rows.append(
            dict(
                batch=len(rows),
                counts={requests[u]: v for u, v in out.num_scheduled_tokens.items()},
                preempted=sorted(requests[u] for u in out.preempted_req_ids or []),
                free=pool.get_num_free_blocks(),
                waiting=len(s.waiting),
                running=len(s.running),
            )
        )
        return out

    def alloc(call, req, *args, **kwargs):
        before = pool.get_num_free_blocks()
        result = call(req, *args, **kwargs)
        if result is None:
            failures.append(
                dict(
                    batch=len(rows),
                    request=requests[req.request_id],
                    free=before,
                    computed=req.num_computed_tokens,
                    query=kwargs.get("num_new_tokens", args[0] if args else None),
                )
            )
        return result

    def victim(call, req, *a, **kw):
        victims.append(
            dict(
                batch=len(rows),
                request=requests[req.request_id],
                computed=req.num_computed_tokens,
                known=req.num_tokens,
                reserved=req.num_output_placeholders,
            )
        )
        return call(req, *a, **kw)

    watch(s.kv_cache_manager, "get_computed_blocks", lookup)
    watch(s, "schedule", schedule)
    watch(s.kv_cache_manager, "allocate_slots", alloc)
    watch(s, "_preempt_request", victim)
    torch.cuda.reset_peak_memory_stats()
    watch(runner, "prepare_inputs", before)
    watch(runner, "prepare_attn", attention)
    watch(runner.model_state, "compute_sample_logits", project)
    torch.cuda.CUDAGraph.replay = launch
    try:
        tokens = drain(e)["tokens"]
    finally:
        torch.cuda.CUDAGraph.replay = replay
    for i, (positions, z) in saved.items():
        probe[i]["pos"] = positions.tolist()
        probe[i]["top"] = z.argmax(-1).tolist()
        assert z.dtype == torch.bfloat16 and torch.isfinite(z).all()
        z.contiguous().view(torch.int16).cpu().numpy().tofile(
            outdir / f"probe-{i}.bf16"
        )
    data["probe"] = probe
    assert len(tokens) == 4 and all(len(t) == 48 for t in tokens.values())
    data.update(
        batches=rows,
        failed_slots=failures,
        victims=victims,
        resumed_lookup=hits,
        answers=tokens,
        after=memory(),
        free=pool.get_num_free_blocks(),
    )


def timeline(e, data, out):
    import torch
    from observe import watch

    for _ in range(3):
        run_round(e, "pair")
    core = e.engine_core.engine_core

    def label(obj, key):
        def trace(call, *args, **kwargs):
            with torch.profiler.record_function("demo/" + key):
                return call(*args, **kwargs)

        watch(obj, key, trace)

    for obj, name in [
        (core.scheduler, "schedule"),
        (core.model_executor, "execute_model"),
        (core.model_executor, "sample_tokens"),
        (core, "_wait_for_output"),
        (core.scheduler, "update_from_output"),
        (e, "step"),
    ]:
        label(obj, name)
    batch(e, "pair")
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        answers = drain(e)["tokens"]
    prof.export_chrome_trace(str(out / "pair.json"))
    from timeline import summarize

    data.update(answers=answers, **summarize(out / "pair.json"))


def measure(e, data, task, out):
    if task == "paired":
        paired(e, data)
    elif task == "time":
        timing(e, data, ["pair", "42", "43", "65", "86"], 21)
    elif task == "load":
        timing(e, data, ["burst"], 7)
    elif task == "pressure":
        pressure(e, data, out)
    elif task == "timeline":
        timeline(e, data, out)
    else:
        raise ValueError(task)


def paired(e, data):
    # One warmed manager. Change only the selected dispatch function at rest.
    manager = (
        e.engine_core.engine_core.model_executor.driver_worker.model_runner.cudagraph_manager
    )
    policy = manager.dispatch
    choices = {"ag": manager.unguarded_dispatch, "guard": policy}
    order = random.Random(91)
    cases = ["pair", "42", "43", "65", "86"]
    reports = []
    for i in range(-3, 24):
        for key in order.sample(cases, len(cases)):
            row = dict(case=key, trial=i, order=order.sample(list(choices), 2))
            for mode in row["order"]:
                assert not active(e)
                manager.dispatch = choices[mode]
                row[mode] = run_round(e, key)
            if i >= 0:
                reports.append(row)
    manager.dispatch = policy
    data["pairs"] = reports
