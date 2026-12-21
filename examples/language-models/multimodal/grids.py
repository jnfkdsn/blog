"""Trace the rows and coordinates of one image. Python standard library only."""

from math import ceil


def qwen(height, width, start=1):
    # Already resized image. A single temporal group, merge 2 x 2 patches of 16 x 16.
    assert height % 32 == width % 32 == 0 and min(height, width) > 0
    h, w = height // 32, width // 32
    positions = [(start, start + i, start + j) for i in range(h) for j in range(w)]
    after = max(max(row) for row in positions) + 1
    end_row = start + len(positions)
    delta = after - end_row
    print(f"Qwen {height}x{width}: {h}x{w}, {len(positions)} vectors")
    if h > 1 and w > 1:
        print("first, next, below:", positions[0], positions[1], positions[w])
    print(
        "end row",
        end_row,
        "coordinate",
        after,
        "delta",
        delta,
        "two rows later",
        end_row + 2 + delta,
    )
    return delta


def deepseek(height, width):
    # In the examples the aspect, minimum area and token limit do not require rescaling.
    assert height * width >= 295936
    ph, pw = ceil(height / 14), ceil(width / 14)
    h, w = ceil(ph / 3), ceil(pw / 3)
    slots = ["start"]
    for i in range(h):
        slots.extend((i, j) for j in range(w))
        slots.append("newline")
    slots.append("end")
    assert len(slots) == h * (w + 1) + 2 <= 1024
    print(
        f"V4.1 {height}x{width}: {ph}x{pw} -> {h}x{w}, {h * w} features, {len(slots)} slots"
    )
    return len(slots)


def regroup():
    # One number per color component, with channels last. Rebuild a 48x48 patch
    # by reading three 16-pixel strips in each row of the larger square.
    def block(i, j, size):
        return [
            ((i * size + y) * 144 + j * size + x) * 3 + c
            for y in range(size)
            for x in range(size)
            for c in range(3)
        ]

    small = [[block(i, j, 16) for j in range(9)] for i in range(6)]
    for u in range(2):
        for v in range(3):
            group = [small[3 * u + i][3 * v + j] for i in range(3) for j in range(3)]
            merged = [
                value
                for i in range(3)
                for y in range(16)
                for j in range(3)
                for value in group[3 * i + j][48 * y : 48 * (y + 1)]
            ]
            assert merged == block(u, v, 48)
            assert merged != [value for b in group for value in b]
    print("Gemma: 54 x 768 -> 6 x 6912, matches direct patches")


if __name__ == "__main__":
    a, b = qwen(256, 256), qwen(128, 512)
    assert (a, b) == (-56, -48)
    assert deepseek(560, 840) == 296 and deepseek(840, 560) == 302
    assert deepseek(504, 673) - deepseek(504, 672) == 12
    regroup()
