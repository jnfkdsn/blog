"""Reference policies. Read after attempting the corresponding exercise."""
from __future__ import annotations

import torch
from torch.fx import Node


def should_save_activation(node: Node) -> bool:
    value = node.meta.get("val")
    return (
        node.op == "call_function"
        and node.target == torch.ops.aten.sigmoid.default
        and isinstance(value, torch.Tensor)
        and value.numel() >= 64
    )


def persistent_xblocks(defaults: list[int]) -> list[int]:
    return sorted(set(defaults) | {2, 4})
