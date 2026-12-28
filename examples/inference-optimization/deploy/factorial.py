"""vLLM 0.11.2. One pool of compiled shapes. Independently vary cache reads and padding."""

import argparse
import time
from bisect import bisect_left
from runner import make, close, save, out, torch, SamplingParams, perf_counter_ns
from vllm.v1.worker.gpu_model_runner import GPUModelRunner as Runner
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.forward_context import get_forward_context

fine = [1, 2, 3, 4, 8, 12, 16, 28, 32, 44, 60, 64, 128, 256]
coarse = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256]


# First sixteen IDs are a shared page. Everything else depends on the client.
def ids(n, client):
    return list(range(711, 727)) + [1000 + client * 100 + i for i in range(n - 16)]


class Policy:
    def __init__(self, engine):
        self.engine = engine
        self.grid = fine
        self.batch = None
        self.record = None
        old_size, old_plan, old_forward = (
            Runner._get_num_input_tokens,
            Scheduler.schedule,
            Runner._model_forward,
        )

        def choose(worker, n):
            padded = self.grid[bisect_left(self.grid, n)]
            if old_size(worker, padded) != padded:
                raise ValueError(f"unavailable capture size {padded}")
            return padded

        def schedule(s):
            plan = old_plan(s)
            self.batch = dict(plan.num_scheduled_tokens)
            return plan

        def body(worker, *args, **kw):
            ctx = get_forward_context()
            metadata = next(iter(ctx.attn_metadata.values()))
            self.record = [
                self.batch,
                int(kw["input_ids"].shape[0]),
                metadata.num_actual_tokens,
                ctx.cudagraph_runtime_mode.name,
            ]
            return old_forward(worker, *args, **kw)

        self.old = (old_size, old_plan, old_forward)
        Runner._get_num_input_tokens, Scheduler.schedule, Runner._model_forward = (
            choose,
            schedule,
            body,
        )

    def restore(self):
        Runner._get_num_input_tokens, Scheduler.schedule, Runner._model_forward = self.old

    def request(self, key, name, seq, n, force=False):
        self.grid = coarse if key[1] == "1" else fine
        params = SamplingParams(
            temperature=0,
            max_tokens=n,
            ignore_eos=True,
            detokenize=False,
            allowed_token_ids=[220] if force else None,
            skip_reading_prefix_cache=(key[0] == "0"),
        )
        self.engine.add_request(name, {"prompt_token_ids": seq}, params)

    def seed(self):
        self.engine.reset_prefix_cache()
        t = perf_counter_ns()
        self.request("00", "seed", ids(32, 0), 1)
        r, _, _ = self.step()
        assert len(r) == 1 and r[0].finished
        return (perf_counter_ns() - t) / 1e6

    def step(self):
        self.record = None
        answers = self.engine.step()
        when = perf_counter_ns()
        counts, padded, actual, mode = self.record
        assert (
            sum(counts.values()) == actual and padded == self.grid[bisect_left(self.grid, actual)]
        )
        assert mode == "PIECEWISE"
        return answers, when, self.record

    def fixed(self, key, case):
        seed = self.seed()
        n, client = case
        self.request(key, "X", ids(n, client), 2)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_mem = torch.cuda.memory_allocated()
        start = perf_counter_ns()
        first, _, plan = self.step()
        torch.cuda.synchronize()
        end = perf_counter_ns()
        high = torch.cuda.max_memory_allocated()
        cached = first[0].num_cached_tokens
        assert cached == (16 if key[0] == "1" else 0) and plan[2] == n - cached
        after, _, next_plan = self.step()
        assert next_plan[2] == 1 and after[0].finished
        tokens = list(after[0].outputs[0].token_ids)
        assert not self.engine.has_unfinished_requests()
        return dict(
            seed=seed,
            ms=(end - start) / 1e6,
            base=start_mem,
            peak=high,
            hit=cached,
            plan=plan,
            output=tokens,
        )

    def serve(self, key, work, force):
        self.seed()
        torch.cuda.synchronize()
        start = perf_counter_ns()
        cursor = 0
        requests = {}
        steps = []
        while cursor < len(work) or self.engine.has_unfinished_requests():
            # A local client queues requests by a fixed clock. One host thread
            # admits due requests between steps. Include any admission delay.
            while cursor < len(work) and perf_counter_ns() >= start + work[cursor][0] * 1000000:
                arrival, n, client, count = work[cursor]
                name = str(cursor)
                enter = (perf_counter_ns() - start) / 1e6
                self.request(key, name, ids(n, client), count, force)
                requests[name] = dict(enter=enter, emitted=[], tokens=[])
                cursor += 1
            if not self.engine.has_unfinished_requests():
                time.sleep(max(0, (start + work[cursor][0] * 1000000 - perf_counter_ns()) / 1e9))
                continue
            begin = (perf_counter_ns() - start) / 1e6
            answers, when, plan = self.step()
            end = (when - start) / 1e6
            steps.append([begin, end, *plan])
            for row in answers:
                r = requests[row.request_id]
                seq = list(row.outputs[0].token_ids)
                assert len(seq) == len(r["tokens"]) + 1
                r.update(tokens=seq, hit=row.num_cached_tokens, done=row.finished)
                r["emitted"].append(end)
        for i, (_, n, client, count) in enumerate(work):
            r = requests[str(i)]
            assert r["done"] and len(r["tokens"]) == count
            if force:
                assert r["tokens"] == [220] * count
        return dict(requests=requests, steps=steps)


def orders(rotate, rounds):
    # Each condition occupies each time slot once per four rounds.
    keys = ["00", "10", "11", "01"]
    for i in range(rounds):
        j = (rotate + i) % 4
        yield keys[j:] + keys[:j]


def main(rotate):
    engine, info = make(True, fine)
    p = Policy(engine)
    try:
        workloads = {
            "cluster": [
                [a, n, 1 + i, 4]
                for i, (a, n) in enumerate(
                    zip(
                        [0, 9, 22, 48, 73, 102, 127, 145, 173, 207],
                        [60, 60, 44, 44, 60, 44, 44, 60, 60, 44],
                    )
                )
            ],
            "spaced": [
                [i * 95, n, 20 + i, 3] for i, n in enumerate([17, 32, 17, 44, 32, 17, 32, 44])
            ],
        }
        cases = {"same": [60, 1], "cross": [44, 2], "all": [32, 0], "tail": [17, 3]}
        for key in next(orders(0, 1)):
            p.fixed(key, cases["same"])
            p.serve(key, workloads["cluster"][:2], True)
        fixed = {}
        for label, case in cases.items():
            rows = []
            for order in orders(rotate, 12):
                rows.append({k: p.fixed(k, case) for k in order})
            fixed[label] = rows
            print(label, {k: (v["plan"], v["output"]) for k, v in rows[0].items()}, flush=True)
        save("fixed", dict(env=info, cases=cases, fine=fine, coarse=coarse, rows=fixed))
        for label, case in list(cases.items())[:2]:
            for key in next(orders(rotate, 1)):
                p.seed()
                p.request(key, "X", ids(*case), 1)
                torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as prof:
                    result, _, plan = p.step()
                    torch.cuda.synchronize()
                assert result[0].outputs[0].token_ids[0] == fixed[label][0][key]["output"][0]
                prof.export_chrome_trace(str(out / f"{label}-{key}.trace"))
        service = {}
        for label, work in workloads.items():
            for mode in ("fixed", "free"):
                results = [
                    {k: p.serve(k, work, mode == "fixed") for k in order}
                    for order in orders(rotate, 4 if mode == "fixed" else 2)
                ]
                print(label, mode, [len(run["10"]["steps"]) for run in results], flush=True)
                service[label + "_" + mode] = results
        save("service", dict(work=workloads, runs=service))
    finally:
        p.restore()
        close(engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotate", type=int, default=0)
    main(parser.parse_args().rotate)
