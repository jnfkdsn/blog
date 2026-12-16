"""Enumerate the 64x64 teaching tile in matrix.md on CPU. No device timings."""
from collections import Counter
from struct import pack, unpack


def ownership():
    # (block row, block col) -> (warp, warp tile row/col, lane, D operand)
    owners = {}
    for warp in range(4):
        wi, wj = divmod(warp, 2)
        for u in range(2):
            for v in range(4):
                for lane in range(32):
                    g, t = divmod(lane, 4)
                    for d in range(4):
                        i = 32 * wi + 16 * u + g + 8 * (d // 2)
                        j = 32 * wj + 8 * v + 2 * t + d % 2
                        assert (i, j) not in owners
                        owners[i, j] = (warp, u, v, lane, d)
    assert set(owners) == {(i, j) for i in range(64) for j in range(64)}
    return owners


def fragments():
    # One dense m16n8k16. Coordinates here are local to a single instruction.
    a, b = {}, {}
    for lane in range(32):
        group, pair = divmod(lane, 4)
        for k in (2 * pair, 2 * pair + 1, 2 * pair + 8, 2 * pair + 9):
            a[group, k] = a[group + 8, k] = lane
            b[k, group] = lane
    assert len(a) == 16 * 16 and len(b) == 16 * 8
    return a, b


def audit(owners, k, n=64, pad_to=16):
    # A loop that can stop at any k16 boundary, or only after two k16 steps.
    assert pad_to in (16, 32) and k > 0 and 0 < n <= 64
    padded = (k + pad_to - 1) // pad_to * pad_to
    calls = Counter()
    useful = 0
    for (_, j), (warp, u, v, _, _) in owners.items():
        for start in range(0, padded, 16):
            calls[warp, u, v, start] += 1
            if j < n:
                useful += max(0, min(16, k - start))
    assert set(calls.values()) == {128}
    assert useful == 64 * n * k
    capacity = len(calls) * 16 * 8 * 16
    assert capacity == 64 * 64 * padded
    print(f"K={k}, N={n}, pad K to multiple of {pad_to}: "
          f"{len(calls)} warp MMA, {useful}/{capacity} MAC, {2*useful} useful FLOP")


def check_tail(owners):
    a, b = fragments()
    assert owners[57, 45] == (3, 1, 1, 6, 3)
    assert (a[9, 2], b[2, 5]) == (5, 21)
    assert owners[63, 60] == (3, 1, 3, 30, 2)
    assert owners[63, 61] == (3, 1, 3, 30, 3)
    assert (a[15, 6], b[6, 4]) == (31, 19)
    print("D[57,45] -> warp, tile row, tile col, lane, d:", owners[57, 45])
    print("D[63,60], k=6 -> A, B, D lanes:", a[15, 6], b[6, 4], owners[63, 60][3])

    # Only the bottom-right tile. Compare correct input masking with the
    # erroneous removal of A operands from lanes with no valid outputs.
    live = {lane for (i, j), (*_, lane, d) in owners.items()
            if i >= 48 and 56 <= j < 61}
    assert 30 in live and 31 not in live
    left, right = {(15, 6): 2}, {(6, 4): 3}
    for drop in (False, True):
        for i in range(16):
            for j in range(5):
                value = sum(left.get((i, k), 0) * right.get((k, j), 0)
                            for k in range(16) if not drop or a[i, k] in live)
                assert value == (6 if (i, j) == (15, 4) and not drop else 0)
                if (i, j) == (15, 4):
                    print("drop A from lanes with no stores:", drop, "D[63,60] =", value)


def check_values():
    # Near 1 the BF16 step is 2^-7. These examples are away from ties.
    for bits in (12, 9):
        x = 1 + 2**-bits
        fp16 = unpack("e", pack("e", x))[0]
        bf16 = round(x * 128) / 128
        assert fp16 == (1 if bits == 12 else x) and bf16 == 1
        print("exact, FP16, BF16 residuals:", x - 1, fp16 - 1, bf16 - 1)
    partial = 1 + 2**-12
    assert unpack("f", pack("f", partial))[0] == partial

    a_values = 64 * 32
    b_bytes = 32 * 64 * 2
    indices_bytes = a_values // 4 * 2 * 2 // 8
    sparse = (a_values // 2) * 2 + indices_bytes + b_bytes
    assert indices_bytes == 256 and sparse == 6400
    print("FP16 inputs (B), dense and packed 2:4:", a_values * 2 + b_bytes, sparse)
    print("FP32 accumulators (B):", 64 * 64 * 4)


if __name__ == "__main__":
    owners = ownership()
    check_tail(owners)
    for k in (32, 40, 48, 64):
        audit(owners, k)
    for k in (40, 48):
        audit(owners, k, pad_to=32)
    audit(owners, 32, n=61)
    check_values()
