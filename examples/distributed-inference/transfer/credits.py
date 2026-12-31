"""Finite page pool. Each entry has one writer or one decode user, never both."""
from argparse import ArgumentParser


def simulate(bypass=False, capacity=4):
    size = {"A0": 3, "A1": 3, "B": 2, "C": 1, "D": 3}
    assert capacity >= max(size.values())
    # One extra attempt. At tick 1 A0 is stale but still capable of writing.
    arrivals = {0: ["A0"], 1: ["A1", "B", "C"], 2: ["D"]}
    occupied, delivered, queue, trace = {}, set(), [], []
    for now in range(64):
        events = []
        for key, (phase, deadline) in list(occupied.items()):
            if deadline != now:
                continue
            if phase == "decode" or key == "A0":
                del occupied[key]
                events.append("retire " + key)
            else:
                assert key not in delivered
                delivered.add(key)
                occupied[key] = ("decode", now + 3)
                events.append("publish " + key)
        queue.extend(arrivals.get(now, []))
        free = capacity - sum(size[k] for k in occupied)
        for key in list(queue):
            if size[key] > free:
                if bypass:
                    continue
                break
            queue.remove(key)
            free -= size[key]
            occupied[key] = ("write", now + (4 if key == "A0" else 2))
            events.append("reserve " + key)
        assert 0 <= free <= capacity
        trace.append((now, free, list(occupied), queue.copy(), events))
        if not queue and not occupied:
            break
    assert delivered == {"A1", "B", "C", "D"} and not occupied
    return trace


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--pages", type=int, default=4)
    args = p.parse_args()
    for bypass in (False, True):
        print("first fit" if bypass else "fifo")
        for row in simulate(bypass, args.pages):
            if row[-1] or row[0] in (1, 2):
                print(*row)
