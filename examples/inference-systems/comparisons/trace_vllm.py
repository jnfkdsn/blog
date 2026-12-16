"""Observe synchronous offline vLLM 0.11.2. No HTTP or latency measurement."""

import json
import os
from hashlib import sha256
from copy import deepcopy
from pathlib import Path
import sys
from time import monotonic_ns

os.environ.update(
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_USAGE_STATS_ENABLED="0",
    VLLM_NO_USAGE_STATS="1",
    DO_NOT_TRACK="1",
    HF_HUB_OFFLINE="1",
    VLLM_ATTENTION_BACKEND="FLASH_ATTN",
    TOKENIZERS_PARALLELISM="false",
    VLLM_HOST_IP="127.0.0.1",
    OMP_NUM_THREADS="1",
)
import torch
import vllm
from vllm import EngineArgs, LLMEngine, SamplingParams
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM

events = []


def record(event, **data):
    # vLLM can append to the very same list again at the next step.
    events.append(dict(event=event, at_ns=monotonic_ns(), **deepcopy(data)))


prepare = GPUModelRunner._prepare_inputs


def observe(self, scheduler_output, *args, **kwargs):
    result = prepare(self, scheduler_output, *args, **kwargs)
    n = scheduler_output.total_num_scheduled_tokens
    size = self.input_batch.num_reqs
    record(
        "packed",
        names=list(self.input_batch.req_ids[:size]),
        inputs=self.input_ids.gpu[:n].tolist(),
        pos=self.positions.gpu[:n].tolist(),
        starts=self.query_start_loc.gpu[: size + 1].tolist(),
        take=result[0].tolist(),
    )
    return result


schedule = Scheduler.schedule


def observe_plan(self):
    result = schedule(self)
    record("plan", counts=dict(result.num_scheduled_tokens))
    return result


free = KVCacheManager.free


def observe_free(self, request):
    result = free(self, request)
    record("free", name=request.request_id)
    return result


project = Qwen2ForCausalLM.compute_logits


def observe_head(self, hidden_states, *args, **kwargs):
    logits = project(self, hidden_states, *args, **kwargs)
    record("head", inputs=list(hidden_states.shape), outputs=list(logits.shape))
    return logits


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "language-models" / "checkpoint"))
    from common import HASHES, REV
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

    path = Path(sys.argv[1]).resolve()
    dest = Path(sys.argv[2])
    if dest.exists():
        raise FileExistsError("choose a new output file")
    for name, expected in HASHES.items():
        digest = sha256()
        with (path / name).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(name)
    cfg = dict(
        dtype="bfloat16",
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enforce_eager=True,
        gpu_memory_utilization=0.38,
        kv_cache_memory_bytes=128 * 1024**2,
        enable_prefix_caching=False,
        async_scheduling=False,
        disable_log_stats=True,
        seed=17,
    )
    assert vllm.__version__ == "0.11.2"
    engine = LLMEngine.from_engine_args(EngineArgs(model=str(path), **cfg))
    GPUModelRunner._prepare_inputs = observe
    Scheduler.schedule = observe_plan
    KVCacheManager.free = observe_free
    Qwen2ForCausalLM.compute_logits = observe_head
    record(
        "engine",
        revision=REV,
        args=cfg,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        vllm=vllm.__version__,
    )

    def add(name, count, score=False):
        prompt = "中国的首都是北京。" if name == "B" else "法国的首都是"
        record("add", name=name, prompt=prompt, count=count, score=score)
        engine.add_request(
            name,
            prompt,
            SamplingParams(
                temperature=0,
                max_tokens=count,
                logprobs=1,
                prompt_logprobs=1 if score else None,
                ignore_eos=True,
            ),
        )

    def step():
        for r in engine.step():
            out = r.outputs[0]
            record(
                "output",
                name=r.request_id,
                prompt=r.prompt_token_ids,
                ids=out.token_ids,
                text=out.text,
                done=out.finish_reason,
                prompt_scores=[
                    None if t is None else t[r.prompt_token_ids[i]].logprob
                    for i, t in enumerate(r.prompt_logprobs or [])
                ],
                scores=[
                    s[token].logprob for s, token in zip(out.logprobs, out.token_ids, strict=True)
                ],
            )

    def drain():
        for _ in range(8):
            if not engine.has_unfinished_requests():
                return
            step()
        raise RuntimeError("did not finish")

    for name in ("first", "warm", "score"):
        add(name, 3, name == "score")
        drain()
    add("A", 4)
    step()
    add("B", 1)
    step()
    add("C", 2)
    drain()
    add("cancel", 8)
    step()
    record("cancel")
    engine.abort_request(["cancel"])
    record("return", pending=engine.has_unfinished_requests())
    add("after", 1)
    drain()
    engine.engine_core.shutdown()
    cleanup_dist_env_and_memory()
    assert [len(e["ids"]) for e in events if e.get("name") == "A" and e["event"] == "output"] == [
        1,
        2,
        3,
        4,
    ]
    assert any(e["event"] == "free" and e["name"] == "cancel" for e in events)
    assert any(e["event"] == "output" and len(e["prompt_scores"]) == 4 for e in events)
    assert any(e["event"] == "packed" and len(e["names"]) == 2 for e in events)
    assert any(e["event"] == "head" for e in events)
    dest.write_text(json.dumps(events, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
