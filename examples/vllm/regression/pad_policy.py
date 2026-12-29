"""A deliberately narrow intervention for the single-GPU Qwen3 experiment."""

from vllm.config import CUDAGraphMode as Mode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as Desc
from vllm.v1.worker.gpu_worker import Worker


def select(desc, requests, rows, uniform, bound, adapters, splits):
    # Keep the original choice unless this specific prefill path is eligible.
    if (
        desc.cg_mode != Mode.PIECEWISE
        or uniform is not None
        or bound is not None
        or adapters != 0
        or desc.num_active_loras != 0
        or splits != 1
        or desc.num_ubatches != 1
        or not 1 <= requests <= 4
        or not 33 <= rows <= 192
        or 2 * desc.num_tokens <= 3 * rows
    ):
        return desc
    return Desc(cg_mode=Mode.NONE, num_tokens=rows, num_reqs=requests)


class GuardedWorker(Worker):
    """Use via EngineArgs(worker_cls='pad_policy.GuardedWorker') in this lab only."""

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        conf = self.vllm_config
        pc = conf.parallel_config
        if (
            pc.world_size != 1
            or pc.data_parallel_size != 1
            or pc.prefill_context_parallel_size != 1
            or conf.speculative_config is not None
            or conf.lora_config is not None
            or conf.model_config.hf_config.model_type != "qwen3"
        ):
            raise ValueError(
                "This policy is only tested for the supplied plain Qwen3 single-rank setup."
            )
        manager = self.model_runner.cudagraph_manager
        if getattr(manager, "pad_guard_installed", False):
            return result
        original = manager.dispatch

        def dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=None,
            num_ubatches=1,
        ):
            desc = original(
                num_reqs,
                num_tokens,
                uniform_token_count,
                num_active_loras,
                max_query_len,
                num_ubatches,
            )
            return select(
                desc,
                num_reqs,
                num_tokens,
                uniform_token_count,
                max_query_len,
                num_active_loras,
                num_ubatches,
            )

        manager.unguarded_dispatch = original
        manager.dispatch = dispatch
        manager.pad_guard_installed = True
        return result
