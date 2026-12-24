"""Single-layer MLA cache reader for the teaching page pool. CPU reference, not a fused kernel."""
from dataclasses import dataclass

import torch


@dataclass
class Work:
    page_visits: int = 0
    row_visits: int = 0
    largest_scores: int = 0
    largest_numerator: int = 0


def content(page):
    """View into [latent(512), position(64)] rows. The leading stride is unchanged."""
    return page[:, :512]


def read_pages(query, frames, table, scale, *, rows, heads, value_view=content):
    """Read a committed table. The m queries are the last m positions, including self.

    query: [H, m, 576] after absorbing the key projection and rotating position channels.
    frames: [capacity, page width, 576]. Return [H, m, 512] before each value projection.
    """
    h, m, d = query.shape
    capacity, width, cols = frames.shape
    if (min(h, m, width, rows, heads) < 1 or m > table.length or d != 576 or cols != d
            or len(table.pages) != (table.length + width - 1)//width
            or any(p < 0 or p >= capacity for p in table.pages)):
        raise ValueError("invalid MLA layout or query range")
    out = query.new_empty(h, m, 512)
    work = Work()
    for a in range(0, h, heads):
        for b in range(0, m, rows):
            q = query[a:a+heads, b:b+rows]
            pos = table.length - m + b + torch.arange(q.size(1), device=q.device)
            peak = q.new_full((*q.shape[:2], 1), -torch.inf)
            mass = torch.zeros_like(peak)
            num = q.new_zeros(*q.shape[:2], 512)
            for j, physical in enumerate(table.pages):
                start = j * width
                valid = min(width, table.length - start)
                page = frames[physical, :valid]
                scores = (q @ page.T) * scale
                col = start + torch.arange(valid, device=q.device)
                scores.masked_fill_(col > pos[:, None], -torch.inf)
                # The first page always contains a visible key. A later page
                # can be fully masked for some rows, so use a running maximum.
                new_peak = torch.maximum(peak, scores.amax(-1, keepdim=True))
                keep = (peak - new_peak).exp()
                weight = (scores - new_peak).exp()
                mass = mass*keep + weight.sum(-1, keepdim=True)
                num = num*keep + weight @ value_view(page)
                peak = new_peak
                work.page_visits += 1
                work.row_visits += valid
                work.largest_scores = max(work.largest_scores, scores.numel())
                work.largest_numerator = max(work.largest_numerator, num.numel())
            out[a:a+heads, b:b+rows] = num / mass
    return out, work
