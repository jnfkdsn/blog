"""Run the release's Python methods on controlled inputs. No process group or GPU job."""

from collections import deque
import json
import os
from types import SimpleNamespace as State
from unittest.mock import Mock, patch


def pool_case(scheduler, defer, last):
    # A real Scheduler method with a stand-in pool and no connector.
    class Case:
        _request_blocks_can_be_freed = scheduler._request_blocks_can_be_freed

    case = Case()
    case.defer_block_free = defer
    case.processed_step_seq, case.sched_step_seq = 6, 8
    case.deferred_frees = deque()
    case.kv_cache_manager = pool = Mock()
    pool.pop_blocks_for_free.return_value = [40, 41]
    returned = []
    pool.free.side_effect = lambda req: returned.append("direct")
    pool.block_pool.free_blocks.side_effect = lambda blocks: returned.extend(blocks)
    scheduler._free_request_blocks(case, State(last_sched_seq=last))
    fence = [seq for seq, blocks in case.deferred_frees]
    states = []
    for tick in (6, 7, 8):
        case.processed_step_seq = tick
        scheduler._drain_deferred_frees(case)
        states.append(returned.copy())
    delayed = defer and last > 6
    assert fence == ([8] if delayed else [])
    assert states == ([[], [], [41, 40]] if delayed else [["direct"]] * 3)
    return dict(defer=defer, last=last, fences=fence, returned=states)


def limits(scheduler):
    class Case:
        num_sampled_tokens_per_step = 1
        _min_in_flight_output_tokens = scheduler._min_in_flight_output_tokens

    # One unresolved verification batch with two draft positions, or
    # three ordinary unresolved batches. Same slots, different minimum.
    stops = []
    for steps in (1, 3):
        req = State(
            num_output_placeholders=3,
            num_output_placeholder_steps=steps,
            num_prompt_tokens=16,
            num_computed_tokens=18,
            max_tokens=3,
        )
        stops.append(scheduler._needs_no_more_steps(Case(), req))
    assert stops == [False, True]
    return stops


def reply_case(mp, available):
    # Exercise collective_rpc itself. Only the clock and message queues are doubles.
    send = Mock()
    queues = [Mock(), Mock()]
    executor = State(
        rpc_broadcast_mq=send,
        response_mqs=queues,
        is_failed=False,
        _next_rpc_id=10,
        futures_queue=deque(),
    )
    waits = []
    status = mp.WorkerProc.ResponseStatus.SUCCESS

    def first(timeout):
        waits.append(timeout)
        return 11, status, "left"

    def second(timeout):
        waits.append(timeout)
        if len(waits) == 2:
            return 10, status, "late"
        if not available:
            raise TimeoutError
        return 11, status, "right"

    queues[0].dequeue.side_effect = first
    queues[1].dequeue.side_effect = second
    clock = Mock()
    clock.monotonic.side_effect = [100, 101, 104, 106]
    with patch.object(mp, "time", clock):
        try:
            result = mp.MultiprocExecutor.collective_rpc(executor, "read", timeout=5)
        except TimeoutError as exc:
            result = str(exc)
    assert waits == [4, 1, 0]
    assert result == (["left", "right"] if available else "RPC call to read timed out.")
    return dict(ready=available, waits=waits, result=result)


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    import vllm
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.executor import multiproc_executor

    if vllm.__version__ != "0.36.0":
        raise RuntimeError("Use vLLM 0.36.0")
    print(
        json.dumps(
            dict(
                pool=[
                    pool_case(Scheduler, *a) for a in ((False, 7), (True, 6), (True, 7))
                ],
                stop=limits(Scheduler),
                reply=[reply_case(multiproc_executor, b) for b in (True, False)],
            )
        )
    )
