"""CPU models of the chapter's software-written FP16 panels and FP32 results.

The swizzled examples start at row zero of a pattern restarted by the writer.
A K slice can start partway through that first row. No GPU is required.
"""
from dataclasses import dataclass, replace


# The PTX mode encodings count down as the swizzle width grows.
SWIZZLE_BYTES = {0: 0, 3: 32, 2: 64, 1: 128}


@dataclass(frozen=True)
class MatrixDescriptor:
    start: int
    leading: int
    stride: int
    mode: int
    base_offset: int = 0

    def pack(self):
        assert self.mode in SWIZZLE_BYTES and 0 <= self.base_offset < 8
        word = self.mode << 62 | self.base_offset << 49
        for shift, value in ((0, self.start), (16, self.leading), (32, self.stride)):
            assert 0 <= value < (1 << 18) and value % 16 == 0
            word |= (value // 16) << shift
        return word

    @classmethod
    def unpack(cls, word):
        byte_fields = [((word >> shift) & 0x3fff) * 16 for shift in (0, 16, 32)]
        return cls(*byte_fields, (word >> 62) & 3, (word >> 49) & 7)

    def address(self, m, k):
        """Read the chapter's K-major 64x16 window, in byte-address units."""
        assert 0 <= m < 64 and 0 <= k < 16
        band, row = divmod(m, 8)
        segment, element = divmod(k, 8)
        width = SWIZZLE_BYTES[self.mode]
        if width == 0:
            return self.start + band*self.stride + segment*self.leading + row*16 + element*2
        linear = self.start + band*self.stride + row*width + segment*16 + element*2
        # Count 128-byte groups relative to the producer's pattern origin.
        # XOR permutes only the 16-byte slots within the row.
        slots = width // 16
        phase = ((linear // 128) - self.base_offset) % slots
        return linear ^ (phase << 4)


def write_bricks(start, *, m_first=False, band_padding=0):
    """Append whole bricks in physical order. Remember which coordinate was written."""
    order = [(band, half) for band in range(8) for half in range(2)]
    if m_first:
        order.sort(key=lambda pair: (pair[1], pair[0]))
    memory = {}
    cursor = start
    for band, half in order:
        for row in range(8):
            for element in range(8):
                memory[cursor] = (8*band + row, 8*half + element)
                cursor += 2
        if half == 1:
            cursor += band_padding
    return memory


def write_panel(start, width):
    """Walk physical slots, label each by the logical segment in that slot."""
    slots = width // 16
    memory = {}
    for row in range(64):
        group = (row*width // 128) % slots
        for slot in range(slots):
            logical_segment = slot ^ group
            for element in range(8):
                address = start + row*width + slot*16 + element*2
                memory[address] = (row, logical_segment*8 + element)
    return memory


def check(desc, memory):
    consumed = MatrixDescriptor.unpack(desc.pack())
    assert consumed == desc
    for row in range(64):
        for k in range(16):
            assert memory[consumed.address(row, k)] == (row, k)
    print(f"0x{desc.pack():016x}   A[9,2] +{desc.address(9, 2)-desc.start:4}"
          f"   A[14,11] +{desc.address(14, 11)-desc.start:4}   1024 coordinates")


def accumulator_owner(m, n):
    """Return (warp in the warpgroup, lane in the warp, FP32 operand index)."""
    warp, row = divmod(m, 16)
    strip, col = divmod(n, 8)
    return warp, (row % 8)*4 + col//2, strip*4 + (row//8)*2 + col%2


def main():
    start = 0x1000
    check(MatrixDescriptor(start, 128, 256, 0), write_bricks(start))
    check(MatrixDescriptor(start, 1024, 128, 0), write_bricks(start, m_first=True))
    check(MatrixDescriptor(start, 128, 288, 0), write_bricks(start, band_padding=32))
    for mode in (3, 2, 1):
        width = SWIZZLE_BYTES[mode]
        check(MatrixDescriptor(start, 16, 8*width, mode), write_panel(start, width))

    # Move the software writer's whole pattern by 128 bytes, then independently
    # read its 64x16 window from the descriptor, including all eight phases.
    panel = MatrixDescriptor(start, 16, 1024, 1)
    origin = 0x1080
    moved = replace(panel, start=origin, base_offset=(origin >> 7) & 7)
    assert moved.pack() == 0x4002004000010108
    relocated = write_panel(origin, 128)
    check(moved, relocated)
    wrong = replace(moved, base_offset=0)
    assert relocated[moved.address(0, 0)] == (0, 0)
    assert relocated[wrong.address(0, 0)] == (0, 8)
    print(f"read A[0,0]: phase 1 -> {moved.address(0, 0):#x}, "
          f"phase 0 -> {wrong.address(0, 0):#x} holds A[0,8]")

    # The second K slice in the actual Triton A descriptor starts 32 bytes
    # later in the same 64-byte-wide panel. Both slices retain phase zero.
    a_panel = write_panel(start, 64)
    for k0 in (0, 16):
        view = MatrixDescriptor(start + 2*k0, 0, 512, 2)
        for row in range(64):
            for k in range(16):
                assert a_panel[view.address(row, k)] == (row, k0 + k)

    # Each slot is unique and the sizes exactly exhaust all 128 threads.
    for columns in (8, 64, 256):
        slots = {accumulator_owner(m, n) for m in range(64) for n in range(columns)}
        expected = {(w, lane, i) for w in range(4) for lane in range(32)
                    for i in range(columns//2)}
        assert slots == expected
        print(f"D[64,{columns}]: {columns//2} FP32 registers per thread")

    memory = write_panel(start, 128)
    # B[k,n] = (k == n), so product (row,n) selects exactly A[row,n].
    for row in range(64):
        for col in range(8):
            m, k = memory[panel.address(row, col)]
            assert 16*m + k == 16*row + col
    naive_address = start + 9*128 + 2*2
    m, k = memory[naive_address]
    assert (m, k) == (9, 10)
    print(f"D[9,2] = {16*9+2}; ignoring the swizzle selects A[{m},{k}] = {16*m+k}")

    for row in (6, 7):
        offsets = [panel.address(row, k) - start for k in (3, 11)]
        assert offsets == {6: [870, 886], 7: [1014, 998]}[row]
        print(f"row {row}, k=3/11: {offsets}")


if __name__ == "__main__":
    main()
