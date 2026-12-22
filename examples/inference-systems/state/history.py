"""Two different history changes: group quantization and an index over exact keys.
All shapes end in [kv_head, position, feature]. No fused kernels required.
"""

from dataclasses import dataclass
import math
import torch

GROUP = 32
PAGE = 16


@dataclass
class Packed:
    bits: int
    channel: bool
    code: torch.Tensor
    lower: torch.Tensor
    step: torch.Tensor

    def tensors(self):
        return (self.code, self.lower, self.step)

    def decode(self, dtype):
        mask = (1 << self.bits) - 1
        parts = [(self.code >> i) & mask for i in range(0, 8, self.bits)]
        digits = torch.stack(parts, dim=-1).flatten(-2)
        values = self.lower.float() + digits.float() * self.step.float()
        matrix = values.flatten(-2).to(dtype)
        return matrix.transpose(-1, -2) if self.channel else matrix


def encode(x, bits, channel):
    """Use FP16 offsets and steps, round to nearest with ties to even.
    channel=True fixes a feature and groups consecutive positions.
    """
    if bits not in (2, 4, 8):
        raise ValueError(bits)
    a = x.transpose(-1, -2) if channel else x
    groups = a.unflatten(-1, (-1, GROUP)).float()
    lo, hi = torch.aminmax(groups, dim=-1, keepdim=True)
    lower = lo.half()
    mask = (1 << bits) - 1
    step = ((hi - lo) / mask).half()
    scale = torch.where(step > 0, step.float(), 1.0)
    digits = ((groups - lower.float()) / scale).round().clamp(0, mask)
    digits = torch.where(step > 0, digits, 0.0).to(torch.uint8)
    lanes = digits.unflatten(-1, (-1, 8 // bits))
    code = lanes[..., 0].clone()
    for j in range(1, 8 // bits):
        code.bitwise_or_(lanes[..., j] << (j * bits))
    return Packed(bits, channel, code, lower, step)


def bounds(keys):
    blocks = keys.unflatten(-2, (-1, PAGE))
    return torch.aminmax(blocks, dim=-2)


def upper(q, extrema):
    """[kv_head, queries_per_kv, width] -> [kv_head, queries_per_kv, pages]."""
    x = q.float()[:, :, None, :]
    lo, hi = (t.float()[:, None] for t in extrema)
    return torch.maximum(x * lo, x * hi).sum(-1) / math.sqrt(q.shape[-1])


def choose(q, extrema, count):
    # One list per KV group. Sort the retained pages in logical order.
    estimate = upper(q, extrema).amax(1)
    return estimate.topk(count).indices.sort(dim=-1).values


def rows(pages):
    return (pages[..., None] * PAGE + torch.arange(PAGE, device=pages.device)).flatten(-2)


def leading(length):
    return max(0, (length - 128) // GROUP * GROUP)


def quota(n):
    return math.ceil((n // PAGE) / 8)
