"""U1 learner exercise: predict lowering op counts / kernel count, and customize fusion.

Read before implementing:
- ``torch/_inductor/ops_handler.py``: ``OpCounterCSE`` (how ``load``, ``constant``
  with CSE deduplication, and arithmetic ops contribute to ``num_ops`` and
  ``nontrivial_read_count``)
- ``torch/_inductor/ir.py``: ``Pointwise.inner_fn_opcount``,
  ``Pointwise.has_large_inner_fn``, ``StorageBox.realize_hint``,
  ``StorageBox.has_exceeded_max_reads``, and ``StorageBox.should_realize_on_reuse``
- ``torch/_inductor/graph.py``: ``GraphLowering.run_node`` (around lines 2150-2257)
- ``torch/_inductor/choices.py``: ``InductorChoices.can_fuse_horizontal``
- ``torch/_inductor/scheduler.py``: ``Scheduler.can_fuse_vertical`` and
  ``Scheduler.dep_size_hint``

Run the checker from the blog repository root:
    python \\
      examples/pytorch-compiler/inductor/fusion/check_u1_exercise.py \\
      examples/pytorch-compiler/inductor/fusion/exercises/u1_fusion_choices.py
"""
from __future__ import annotations

from torch._inductor.choices import InductorChoices
from torch._inductor.scheduler import BaseSchedulerNode, Scheduler


def predict_stencil_lowering(
    k: int,
    taps: int,
    threshold: int,
) -> tuple[list[int], int]:
    """Predict ``(pre_fusion_opcounts, num_launched_kernels)`` without calling ``torch.compile``.

    Target function compiled on CUDA with ``options={"realize_opcount_threshold": threshold}``
    (for ``0 <= k <= 12``, ``2 <= taps <= 8``, ``1 <= threshold <= 40``):

        def curve_then_stencil(x: torch.Tensor) -> torch.Tensor:
            if k == 0:
                a = x * 1.1 + 0.05
            else:
                a = x
                for _ in range(k):
                    a = torch.tanh(a * 1.1 + 0.05)
            n = x.numel()
            w = n - taps + 1
            acc = a[0:w]
            for i in range(1, taps):
                acc = acc + a[i : w + i]
            return acc

    Return:
    - ``pre_fusion_opcounts``: list of ``Pointwise.inner_fn_opcount().num_ops``
      values for every ``ComputedBuffer`` realized during ``GraphLowering``, in
      realization order (corresponding to the nodes in ``ir_pre_fusion.txt``).
    - ``num_launched_kernels``: number of CUDA kernels launched after Scheduler
      fusion.

    Hints from source:
    - Check what ``OpCounterCSE`` counts for ``ops.load`` and repeated
      ``ops.constant`` calls inside the same ``Pointwise`` node vs across a
      newly realized ``ComputedBuffer`` boundary.
    - Check why ``has_exceeded_max_reads()`` inside the ``k``-loop calls
      ``realize_hint()`` (and what ``nontrivial_read_count`` equals there),
      versus what ``mark_reuse`` calls at ``a`` when ``taps >= 2``, versus what
      happens at each ``acc = acc + a[i : w + i]`` step and at graph ``output``.
    - Notice whether the threshold comparison in ``has_large_inner_fn`` is ``>``
      or ``>=``.
    """
    raise NotImplementedError("Derive and return (pre_fusion_opcounts, num_launched_kernels)")


class SelectiveHorizontalChoices(InductorChoices):
    """Reject horizontal fusions that only share a tiny broadcast input.

    This part practises the extension point, not a known optimization. Default
    ``InductorChoices.can_fuse_horizontal`` accepts any pair with
    ``shared_data_score >= score_fusion_memory_threshold`` (10 bytes), so two
    64 MiB branches sharing only a 4 KiB ``bias[1024]`` (score 4096) become one
    kernel. On the author's RTX 4060 the fused and split versions run within
    measurement noise (about 1.2 ms each); the checker prints both timings so
    you can judge the policy yourself.

    Keep vertical fusions untouched. For horizontal fusions:
    1. Respect ``InductorChoices.can_fuse_horizontal(...)`` first.
    2. Compute each node's total read+write traffic in bytes from
       ``node.read_writes.reads | node.read_writes.writes`` using
       ``scheduler.dep_size_hint(dep, count_bytes=True)``.
    3. Allow the horizontal fusion only when ``shared_data_score`` is at least
       ``MIN_SHARED_RATIO`` (5%) of ``min(io_bytes_node1, io_bytes_node2)``.

    Install the policy with ``V.set_choices_handler(SelectiveHorizontalChoices())``.
    ``config.inductor_choices_class`` is read only when ``V.choices`` is first
    created in a thread, so patching it later has no effect.
    """

    MIN_SHARED_RATIO = 0.05

    @staticmethod
    def can_fuse_horizontal(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        raise NotImplementedError("Implement the horizontal shared-bytes ratio check")
