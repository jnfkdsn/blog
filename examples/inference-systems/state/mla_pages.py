"""Chapter 23. Read one MLA layer through engine.pages with noncontiguous physical pages."""
from argparse import ArgumentParser
import math
from pathlib import Path
import sys

import torch

EXAMPLES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXAMPLES / "inference-systems"))
sys.path.insert(0, str(EXAMPLES / "language-models/history"))
from engine.pages import Pool
from engine.latent import read_pages, content
from lite import frequencies, parts, rms
from mla import read, rotate

N, M, H = 37, 8, 16
SCALE = (1 + 0.1 * 0.707 * math.log(40))**2 / math.sqrt(192)


def inputs(folder):
    pos, freq = torch.arange(N), frequencies()
    if folder is None:
        torch.manual_seed(23)
        qc = torch.randn(N, H, 128, dtype=torch.double)
        qr = torch.randn(N, H, 64, dtype=torch.double)
        c = torch.randn(N, 512, dtype=torch.double)
        pe = torch.randn(N, 64, dtype=torch.double)
        up = torch.randn(H, 256, 512, dtype=torch.double) / math.sqrt(512)
    else:
        # Use the exact first-layer tensors from the language-model course.
        emb, gain, raw = parts(folder, False, None)
        g, a, b, _, q = raw.split([512, 576*2048, 4096*512, 2048*2048, 3072*2048])
        ids = ([3, 1, 4, 1, 5, 9, 2, 6]*5)[:N]
        x = rms(emb.view(16, 2048)[ids], gain)
        qc, qr = (x @ q.view(3072, 2048).T).view(N, H, 192).split([128, 64], -1)
        c, pe = (x @ a.view(576, 2048).T).split([512, 64], -1)
        c = rms(c, g)
        up = b.view(H, 256, 512)
    uk, uv = up.split(128, dim=1)
    return qc[-M:], rotate(qr, pos, freq)[-M:], c, rotate(pe[:, None], pos, freq), uk, uv


def wrong_width(page):
    # Deliberate addressing bug. Restart at each physical page, then step by 512.
    return page.flatten()[:len(page)*512].view(-1, 512)


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(1)
    qc, qr, c, r, uk, uv = inputs(folder)
    # Independent reference expands keys AND values before dot products.
    _, _, expanded = read(qc, qr, c, r, uk, uv, SCALE, False)
    expanded = expanded.transpose(0, 1)  # [query, head, feature] -> [head, query, feature]
    cache = torch.cat([c, r[:, 0]], -1)
    q = torch.cat([qc.transpose(0, 1) @ uk, qr.transpose(0, 1)], -1)
    score = (q @ cache.T) * SCALE
    score.masked_fill_(torch.arange(N) > torch.arange(N-M, N)[:, None], -torch.inf)
    dense = score.softmax(-1) @ content(cache)
    torch.testing.assert_close(dense @ uv.transpose(1, 2), expanded, atol=1e-10, rtol=0)
    print("first layer" if folder else "synthetic", "cache", tuple(cache.shape),
          "value strides", content(cache).stride())

    frames = cache.new_full((4, 16, 576), torch.nan)
    pool = Pool(len(frames), frames.size(1), [2, 0, 3, 1])
    pool.open("A")
    for size in (N-M, M):
        draft = pool.reserve("A", size, None)
        for i in range(draft.length-size, draft.length):
            frames[draft.locate(i, pool.width)].copy_(cache[i])
        pool.finish("A", draft)
    table = pool.current("A")
    print("logical pages -> frames", table.pages, "valid rows in last page", N % pool.width)
    print("rows heads visits rows_read max_score_elements max_numerator_elements")
    for rows, heads in [(1, 1), (4, 1), (4, 4), (8, 16)]:
        got, work = read_pages(q, frames, table, SCALE, rows=rows, heads=heads)
        torch.testing.assert_close(got, dense, atol=1e-10, rtol=0)
        assert work.row_visits == N * math.ceil(H/heads) * math.ceil(M/rows)
        print(rows, heads, work.page_visits, work.row_visits, work.largest_scores,
              work.largest_numerator)
    print("paged vs contiguous max", f"{(got-dense).abs().max().item():.4g}")
    first = frames[table.pages[0]]
    assert first.is_contiguous() and content(first).stride() == (576, 1)
    i, j = (wrong_width(first) != content(first)).nonzero()[0].tolist()
    assert (i, j) == (1, 0)
    assert torch.equal(wrong_width(first)[1, :64], cache[0, 512:])
    wrong, _ = read_pages(q, frames, table, SCALE, rows=8, heads=16, value_view=wrong_width)
    gap = (wrong - dense).abs().max().item()
    assert gap > 1e-6
    print("first wrong value (zero-based row, channel)", (i, j),
          "latent output max error", f"{gap:.6g}")

    def copy(src, dst, count):
        frames[dst, :count].copy_(frames[src, :count])

    # Move the partly filled last page. A stale lookup or a read of padding now sees NaN.
    old, new = pool.move("A", 2, copy)
    frames[old].fill_(torch.nan)
    table = pool.current("A")
    moved, _ = read_pages(q, frames, table, SCALE, rows=3, heads=5)
    torch.testing.assert_close(moved, dense, atol=1e-10, rtol=0)
    torch.testing.assert_close(moved @ uv.transpose(1, 2), expanded, atol=1e-10, rtol=0)
    print("moved", old, "to", new, "new table", table.pages, "expanded head outputs OK")
    pool.drop("A")
    assert len(pool.free()) == len(frames)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--lite", type=Path, help="verified V2-Lite ranges from lite.py")
    run(p.parse_args().lite)
