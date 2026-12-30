"""Byte counts under explicit assumptions. No framework or measured GPU times."""

from math import ceil

GiB = 1 << 30
MiB = 1 << 20


def page_limit(budgets, footprints):
    if not budgets or len(budgets) != len(footprints) or min(footprints) <= 0:
        raise ValueError("need one positive page size per device")
    if min(budgets) < 0:
        return None
    return min(b // s for b, s in zip(budgets, footprints, strict=True))


def deployment(tp, kv_copies=1, extra=0):
    # Hypothetical 32 GiB model. Only rank 0 has the extra workspace.
    if tp not in (1, 2, 4) or kv_copies not in (1, 2) or kv_copies > tp or extra < 0:
        raise ValueError("unsupported layout")
    free = [(24 - 4) * GiB - 32 * GiB // tp] * tp
    free[0] -= extra
    page = 16 * (256 << 10) * kv_copies // tp
    return page_limit(free, [page] * tp)


def total_pages(lengths, shared=0):
    """All sequences in one pool share the same initial complete pages."""
    if not lengths or min(lengths) < 0 or not 0 <= shared <= min(lengths) // 16:
        raise ValueError("invalid shared prefix length in pages")
    return shared + sum((n + 15) // 16 - shared for n in lengths)


def groups(start, end):
    if not 0 <= start <= end <= 3072:
        raise ValueError("outside down projection")
    return set(range(start // 128, (end - 1) // 128 + 1)) if end > start else set()


def metadata(tp):
    if tp <= 0 or 3072 % tp:
        raise ValueError("use equal slices")
    width = 3072 // tp
    copies = sum(len(groups(a, a + width)) for a in range(0, 3072, width))
    return copies, copies * (1024 * 2 + 128 * 4)


def nibble(word, j):
    return (word >> (4 * [0, 4, 1, 5, 2, 6, 3, 7][j % 8])) & 15


def main():
    q, z = nibble(0x658416C9, 1), nibble(0x88976788, 1)
    print(
        "Q[0,1] code, zero and reconstructed value", q, z, (q - z) * 0.0080413818359375
    )
    assert (q, z) == (4, 7)
    assert groups(192, 384) == {1, 2} and (192 + 64) // 128 == 2
    assert metadata(16) == (32, 81920)
    for p in (1, 2, 4, 8, 16):
        print("down", p, "group copies and bytes", metadata(p))
    for p, c in ((1, 1), (2, 1), (4, 1), (4, 2)):
        pages = deployment(p, c)
        print(
            "TP",
            p,
            "KV copies",
            c,
            "pages per replica",
            pages,
            "slots",
            None if pages is None else 16 * pages,
        )
    assert [deployment(1), deployment(2), deployment(4), deployment(4, 2)] == [
        None,
        2048,
        12288,
        6144,
    ]
    assert deployment(2, extra=256 * MiB) == 1920
    for n in [1009, 1025]:
        print(
            "32 requests",
            n,
            "pages",
            total_pages([n] * 32),
            "sharing 8",
            total_pages([n] * 32, 8),
        )
    assert total_pages([1025] * 32, 8) == 1832
    assert total_pages([1009] * 32) == 2048
    assert ceil(40000 / 16) == 2500


if __name__ == "__main__":
    main()
