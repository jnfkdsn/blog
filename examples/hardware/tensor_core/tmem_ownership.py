"""Reconstruct the two 64x64 TTGIR layouts used in the SM100 epilogue.

Only standard Python is needed. Each (warp, lane, word) identifies one
FP32 value. Four consecutive words form one thread's vector store.
"""
from collections import defaultdict
from itertools import product


def tmemory_reader(warp, lane, word):
    """Forward map of #linear after ttng.tmem_load, for this 64x64 tile."""
    return 16 * warp + lane % 16, 32 * (lane // 16) + word


def row_writer(warp, lane, word):
    """Forward map of the original #blocked result store."""
    return 8 * (word // 4) + 2 * warp + lane // 16, 4 * (lane % 16) + word % 4


def owners(layout):
    by_cell = {layout(warp, lane, word): (warp, lane, word)
               for warp, lane, word in product(range(4), range(32), range(32))}
    assert set(by_cell) == set(product(range(64), repeat=2))
    return by_cell


def sector_counts(layout):
    """Count aligned 32-byte sectors separately for each warp and v4 store."""
    per_instruction = defaultdict(set)
    for warp, lane, word in product(range(4), range(32), range(32)):
        row, col = layout(warp, lane, word)
        sector = 4 * (64 * row + col) // 32
        per_instruction[warp, word // 4].add(sector)
    return (len(set.union(*per_instruction.values())),
            sum(map(len, per_instruction.values())), len(per_instruction[0, 0]))


if __name__ == '__main__':
    src, dst = owners(tmemory_reader), owners(row_writer)
    for cell in ((9, 5), (17, 5)):
        print(f'D{cell}: reader {src[cell]}, row writer {dst[cell]}')
    crossed = sum(src[cell][0] != dst[cell][0] for cell in src)
    print(f'{crossed} / {len(src)} results change warp')
    assert crossed == 3072
    for layout, expected in ((row_writer, (512, 512, 16)),
                             (tmemory_reader, (512, 1024, 32))):
        counts = sector_counts(layout)
        assert counts == expected
        print(f'{layout.__name__}: {counts[0]} distinct sectors, '
              f'{counts[1]} across all warp stores, {counts[2]} for the first store')
