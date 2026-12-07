"""Author reference solution for U1 exercise (do not copy without implementing)."""
from __future__ import annotations

from torch._inductor.choices import InductorChoices
from torch._inductor.scheduler import BaseSchedulerNode, Scheduler


def predict_stencil_lowering(
    k: int,
    taps: int,
    threshold: int,
) -> tuple[list[int], int]:
    # Under OpCounterCSE:
    # - `a` performs 1 load(x) + 2 constants (1.1, 0.05, CSE-deduplicated across steps)
    #   + (2 ops [mul, add] when k == 0 else 3*k ops [mul, add, tanh]).
    # - Inside the k-loop (users == 1), has_exceeded_max_reads() calls realize_hint(),
    #   which checks nontrivial_read_count > 1; since a reads x at 1 index, it stays inline.
    # - At `a` (users == taps >= 2), should_realize_on_reuse checks num_ops > threshold.
    curve_compute = 2 if k == 0 else 3 * k
    a_ops = 1 + 2 + curve_compute

    opcounts: list[int] = []
    a_realized = a_ops > threshold
    if a_realized:
        opcounts.append(a_ops)

    # Start acc = a[0:w]
    if a_realized:
        acc_ops = 1          # load(buf_a, d0)
        has_consts = False
    else:
        acc_ops = a_ops      # 1 load(x) + 2 consts + curve_compute
        has_consts = True

    for i in range(1, taps):
        if a_realized:
            acc_ops += 1 + 1  # load(buf_a, d0 + i) + add
        else:
            consts = 0 if has_consts else 2
            acc_ops += 1 + consts + curve_compute + 1
            has_consts = True

        # After adding >= 2 taps, nontrivial_read_count >= 2 > 1, so
        # has_exceeded_max_reads() -> realize_hint() realizes whenever acc_ops > threshold;
        # the final step (i == taps - 1) is also unconditionally realized as graph output.
        if acc_ops > threshold or i == taps - 1:
            opcounts.append(acc_ops)
            acc_ops = 1
            has_consts = False

    # Stencil partial-sum buffers all share domain [N - taps + 1] at index d0 and fuse
    # vertically into 1 kernel; if `a` was realized on domain [N], its multi-offset
    # reads prevent vertical fusion with the stencil, leaving 2 kernels.
    num_kernels = 2 if a_realized else 1
    return opcounts, num_kernels


def _node_io_bytes(scheduler: Scheduler, node: BaseSchedulerNode) -> int:
    deps = node.read_writes.reads | node.read_writes.writes
    return sum(scheduler.dep_size_hint(dep, count_bytes=True) for dep in deps)


class SelectiveHorizontalChoices(InductorChoices):
    MIN_SHARED_RATIO = 0.05

    @staticmethod
    def can_fuse_horizontal(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        if not InductorChoices.can_fuse_horizontal(
            scheduler, node1, node2, shared_data_score
        ):
            return False
        smaller_io = min(
            _node_io_bytes(scheduler, node1),
            _node_io_bytes(scheduler, node2),
        )
        if smaller_io <= 0:
            return True
        return shared_data_score >= SelectiveHorizontalChoices.MIN_SHARED_RATIO * smaller_io
