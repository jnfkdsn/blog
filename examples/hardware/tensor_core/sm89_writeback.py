"""Replay the final shared-memory exchange of one saved Triton kernel on CPU.

Reference: blog/examples/triton/results/modern_matrix/sm89_s1/kernel.ptx
Each index below is a byte offset or a PTX virtual register number. This
translation is specific to lines 301-429 of that file, not a GPU layout rule.
"""


def store_base(tid):
    # Lines 314-326. bfe.s32 of a single bit sign-extends it to 0 or -1.
    r140 = (tid << 4) & 384
    r141 = (tid << 3) & 528
    r144 = -(tid & 1) & 4160
    r146 = -((tid >> 2) & 1) & 2080
    return r140 | r141 | r144 | (r146 ^ (tid & 32))


def load_base(tid):
    # Lines 352-359. r10 is the index within a group of eight times 16 B.
    r153 = (tid << 2) & 384
    r154 = (tid << 7) & 1024
    r155 = 2080 if tid & 16 else 0
    r156 = (tid & 7) * 16 | r153
    return (r156 ^ r155) | r154


def trace():
    # The two groups of stores reuse the same shared space across a barrier.
    result = {}
    for row_group in range(2):
        shared = {}
        for tid in range(128):
            base = store_base(tid)
            # st.shared.v4, lines 329-348 and 369-384
            for addr, reg in ((base, 162), (base + 1024, 170),
                              (base ^ 64, 166), ((base ^ 64) + 1024, 174)):
                for slot in range(4):
                    offset = addr + 4 * slot
                    assert offset not in shared
                    shared[offset] = (tid, reg + row_group * 16 + slot)
        assert len(shared) == 2048
        for tid in range(128):
            base = load_base(tid)
            # ld.shared.v4, lines 360-365 and 388-391
            for addr, reg in ((base, 106), (base + 512, 114),
                              (base ^ 4160, 108), ((base ^ 4160) + 512, 116)):
                for slot, delta in enumerate((0, 1, 4, 5)):
                    offset = addr + 4 * slot
                    producer, acc = shared.pop(offset)
                    dst = reg + row_group * 16 + delta
                    # st.global.v4, lines 301-311 and 394-429
                    vector, element = divmod(dst - 106, 4)
                    byte = tid * 16 + vector * 2048 + element * 4
                    ij = divmod(byte // 4, 64)
                    assert ij not in result
                    result[ij] = (producer, acc, offset, tid, dst, byte)
        assert not shared
    return result


if __name__ == "__main__":
    result = trace()
    assert len(result) == 4096
    for i in range(64):
        for j in range(64):
            tid, acc = result[i, j][:2]
            warp, lane = divmod(tid, 32)
            # Check the interleaved placement inferred from the write addresses.
            assert warp == (i // 16 % 2) * 2 + j // 8 % 2
            assert lane == 4 * (i % 8) + (j % 8) // 2
            d = 2 * (i % 16 // 8) + j % 2
            assert acc == 162 + 16 * (i // 32) + 4 * (j // 16) + d
    print("D[57,45]: producer, acc, shared byte, writer, reg, output byte")
    print(result[57, 45])
    assert result[57, 45] == (102, 189, 3612, 27, 135, 14772)
