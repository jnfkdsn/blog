"""Small offline control: same-version calls, CPU or CUDA, no overlap."""
from itertools import product

from targets.partition import Region, schedule, transfer_cost


def experiment():
    region = Region(8, 3, 5, ("Y",))
    cpu = schedule(region, "cpu")["score"]
    cold = schedule(region, "cuda")["score"]
    warm = cold - sum(transfer_cost(region.sizes()[k]) for k in ("W", "b"))
    print("CPU", cpu, "GPU cold", cold, "GPU warm", warm)

    def charge(routes):
        total, resident = 0., False
        for route in routes:
            if route == "G":
                total += warm if resident else cold
                resident = True
            else:
                total += cpu
        return total

    for length in (1, 2, 3):
        # Greedy chooses from the current state, without a forced initial upload.
        greedy = ""
        for _ in range(length):
            price = warm if "G" in greedy else cold
            greedy += "G" if price < cpu else "C"
        histories = ("".join(p) for p in product("CG", repeat=length))
        best = min(histories, key=charge)
        print(length, "greedy", greedy, charge(greedy), "offline", best, charge(best))


if __name__ == "__main__":
    experiment()
