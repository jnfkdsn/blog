"""Enumerate logical addresses and the two independent completion conditions."""
from itertools import permutations, product


def source_tile(width, height, pitch, x, y):
    return [2 * (x + dx) + pitch * (y + dy)
            if x + dx < width and y + dy < height else None
            for dy, dx in product(range(4), range(16))]


def check_delivery():
    # Two asynchronous 64-byte loads, two participants on one full barrier.
    # First thread adds all 128 expected bytes and arrives before requests.
    for events in permutations(["second arrival", "first copy", "second copy"]):
        arrivals, remaining = 1, 128
        for i, event in enumerate(events):
            if event == "second arrival":
                arrivals -= 1
            else:
                remaining -= 64
            assert (arrivals == remaining == 0) == (i == 2)


if __name__ == "__main__":
    check_delivery()
    for pitch in (128, 160, 256):
        for y in range(16):
            for x in range(0, 64, 8):
                addresses = source_tile(64, 16, pitch, x, y)
                for i, address in enumerate(addresses):
                    if address is not None:
                        assert divmod(address, pitch) == (y + i // 16, 2*(x + i%16))
    for generation in range(3):
        addrs = source_tile(64, 16, 160, 16, 3 + 4*generation)
        print(f"generation={generation} parity={generation%2} bytes=128 first={addrs[0]} last={addrs[-1]}")
