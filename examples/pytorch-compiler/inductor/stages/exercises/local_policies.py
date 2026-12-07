"""Complete the two small policies while reading chapters 2 and 6.

The runner supplies the AOT graphs, upstream heuristics and result checks.
"""
from __future__ import annotations

import torch
from torch.fx import Node


def should_save_activation(node: Node) -> bool:
    """Save aten.sigmoid.default results with at least 64 elements.

    Other nodes keep the partitioner's default policy. The exercise uses
    static shapes; node.meta['val'] supplies a tensor's shape and dtype.
    """
    # TODO A: check the node kind, operator and result size.
    raise NotImplementedError("Complete should_save_activation in chapter 2")


def persistent_xblocks(defaults: list[int]) -> list[int]:
    """Add XBLOCK 2 and 4, retaining defaults, sorted without duplicates.

    The upstream heuristic will enforce its block-size and shape conditions.
    Leave the incoming list unchanged.
    """
    # TODO B: extend the candidate list, leaving filtering to the real compiler.
    raise NotImplementedError("Complete persistent_xblocks in chapter 6")
