"""Two stage transfers on a teaching topology. Link bounds, no device timing."""

from collections import Counter
from itertools import pairwise

# Each host has two PCIe switches A and B below S, and two NICs below S.
# Labels refer to the sample host inventory, not CUDA ordinals.
DEVICES = {
    "41:00.0": ("G0", "A"),
    "42:00.0": ("G1", "A"),
    "61:00.0": ("G2", "B"),
    "62:00.0": ("G3", "B"),
}
NICS = {"71:00.0": "N0", "72:00.0": "N1"}


def leg(host, bdf, port):
    gpu, switch = DEVICES[bdf]
    return [host + "." + name for name in (gpu, switch, "S", NICS[port])]


def paths(second_gpu="61:00.0", second_port="72:00.0", last_gpu="61:00.0"):
    # First message goes from rank 0 to rank 2. Second goes from 1 to 3.
    for src, dst, port in (
        ("41:00.0", "41:00.0", "71:00.0"),
        (second_gpu, last_gpu, second_port),
    ):
        # Direct cable from L.Ni to R.Ni.
        yield leg("L", src, port) + leg("R", dst, port)[::-1]


def loads(routes, size=1_000_000):
    used = Counter()
    for path in routes:
        for edge in pairwise(path):
            used[edge] += size
    return used


def bounds(used):
    # GB/s (decimal): 25 between hosts, 32 on each PCIe edge.
    return {
        (u, v): n / (1000 * (25 if u[0] != v[0] else 32)) for (u, v), n in used.items()
    }


if __name__ == "__main__":
    for gpu in ("61:00.0", "42:00.0"):
        for nic in ("72:00.0", "71:00.0"):
            routes = list(paths(gpu, nic))
            for rank, path in enumerate(routes):
                print(f"{rank} -> {rank + 2}", " -> ".join(path))
            used = loads(routes)
            times = bounds(used)
            slow = max(times.values())
            for edge, t in times.items():
                print(
                    " -> ".join(edge),
                    used[edge],
                    "B",
                    t,
                    "us",
                    "*" if t == slow else "",
                )
            print("lower bound", slow, "us\n")
