"""Offline public interface. Run with an existing Qwen3-1.7B directory."""

import sys
from pathlib import Path

PROMPT = "The first few days of the week are Monday, Tuesday, Wednesday, Thursday,"


def main():
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=str(Path(sys.argv[1]).resolve(strict=True)),
        dtype="bfloat16",
        max_model_len=192,
        max_num_seqs=4,
        max_num_batched_tokens=192,
        block_size=16,
        gpu_memory_utilization=0.60,
        kv_cache_memory_bytes=96 * 1024**2,
        seed=17,
        enforce_eager=True,
        enable_prefix_caching=True,
        async_scheduling=False,
    )
    params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)
    (result,) = engine.generate([PROMPT], params, use_tqdm=False)
    answer = result.outputs[0]
    print("prompt", result.prompt_token_ids)
    print("completion", list(answer.token_ids), repr(answer.text), answer.finish_reason)


if __name__ == "__main__":
    main()
