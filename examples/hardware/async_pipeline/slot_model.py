"""Two independent servers: one copies whole tiles, one consumes them in order."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    index: int
    slot: int
    copy_start: int
    ready: int
    read_start: int
    released: int


def schedule(count, slots, copy_time, use_time):
    """Intervals are half open. In this model the final read is at stage end."""
    if count < 0 or min(slots, copy_time, use_time) < 1:
        raise ValueError("expected nonnegative count and positive capacities/durations")
    free = [0] * slots
    copy_end = use_end = 0
    trace = []
    for index in range(count):
        slot = index % slots
        start = max(copy_end, free[slot])
        copy_end = start + copy_time
        read = max(copy_end, use_end)
        use_end = read + use_time
        free[slot] = use_end
        trace.append(Tile(index, slot, start, copy_end, read, use_end))
    return trace


def payload(values, tile, width):
    start = tile * width - 1
    return [values[i] if 0 <= i < len(values) else 0
            for i in range(start, start + width + 2)]


def stencil(values, width, slots):
    """Replay completions/last uses on physical slots; unused outputs are masked."""
    count = (len(values) + width - 1) // width
    events = []
    for tile in schedule(count, slots, 3, 4):
        events.append((tile.ready, "fill", tile))
        events.append((tile.released, "read", tile))
    buffers = [None] * slots
    result = []
    for _, action, tile in sorted(events, key=lambda event: event[:2]):
        if action == "fill":
            assert buffers[tile.slot] is None
            buffers[tile.slot] = payload(values, tile.index, width)
        else:
            data = buffers[tile.slot]
            length = min(width, len(values) - tile.index * width)
            result.extend(data[i] + 2 * data[i+1] + data[i+2] for i in range(length))
            buffers[tile.slot] = None
    return result


def early_overwrite(values):
    # Explicit interleaving: pixel 3 holds its first two terms in a register.
    slot = payload(values, 0, 4)
    partial = slot[3] + 2 * slot[4]
    good = partial + slot[5]
    slot[:] = payload(values, 2, 4)
    return good, partial + slot[5]


if __name__ == "__main__":
    x = list(range(1, 17))
    for t in schedule(4, 2, 3, 4):
        print(f"tile {t.index}, S{t.slot}: copy [{t.copy_start},{t.ready}), "
              f"use [{t.read_start},{t.released})")
    print("y =", stencil(x, 4, 2))
    print("y[3] before / after early overwrite =", *early_overwrite(x))
    for copy, use in [(3, 4), (3, 2)]:
        times = [schedule(4, slots, copy, use)[-1].released for slots in (1, 2)]
        print(f"copy={copy}, use={use}, four tiles, serial / double =", *times)
