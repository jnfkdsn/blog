"""Deterministic eight-card thought experiment. No hardware timing or fitting."""

from dataclasses import dataclass
from math import ceil
from argparse import ArgumentParser


@dataclass(frozen=True)
class Plan:
    name: str
    dp: int
    pp: int
    tp: int
    # Time unit: 1/4 ms. Identical stages, separate transfer and feedback.
    service: int
    send: int = 0
    feedback: int = 0

    def capacity(self, chains):
        # Four requests per chain, 4096 slots each. Reserve at least one chain
        # per active replica. Idle replicas still load their weights.
        assert self.dp * self.pp * self.tp == 8
        per = ceil(chains / self.dp)
        weights = 32 / (self.tp * self.pp)
        kv = per * 4 * 4096 * 32 * 8 * 2 * 128 * 2 / (self.tp * self.pp) / 2**30
        return weights, kv

    def traffic(self):
        # Per microbatch, sum over all senders. Ring all-reduce twice per layer.
        payload = 4 * 4096 * 2
        ring = 2 * 32 * 2 * (self.tp - 1) * payload
        forward = (self.pp - 1) * self.tp * payload
        back = (self.pp - 1) * self.tp * 4 * 4
        return ring, forward, back

    def cycle(self, m):
        critical = self.pp * self.service + self.send + self.feedback
        period = max(self.service, self.send, self.feedback, critical / m)
        return critical / 4, period / 4, 1 - self.service / period


PLANS = [
    Plan("A", 2, 2, 2, 8, 1, 1),
    Plan("B", 2, 1, 4, 12),
    Plan("C", 1, 2, 4, 6, 3, 1),
    Plan("D", 4, 1, 2, 16),
]


def drive(p, m, noise):
    """Earliest starts, cyclic chain order. Measure successive feedback arrivals."""
    ready = [0] * m
    first = link = last = back = 0
    gaps = []
    for k in range(300):
        chain = k % m
        prev = ready[chain]
        # Only stage 1 is disturbed. The TP group waits for its slowest member.
        offsets = {
            "none": (),
            "together": (10,) * p.tp,
            "apart": tuple(10 + 20 * i for i in range(p.tp)),
        }[noise]
        delay = 8 if k % 100 in offsets else 0
        first = max(first, prev) + p.service + delay
        if p.pp == 1:
            done = first
        else:
            link = max(first, link) + p.send
            last = max(link, last) + p.service
            back = max(last, back) + p.feedback
            done = back
        ready[chain] = done
        gaps.append(done - prev)
    assert gaps[100:200] == gaps[200:]
    sample = sorted(g / 4 for g in gaps[200:])
    return sample[98], sample[-1], sample


def report(chains):
    for p in PLANS:
        if chains > p.dp and chains % p.dp:
            raise ValueError("use balanced replicas")
        m = ceil(chains / p.dp)
        w, kv = p.capacity(chains)
        latency, period, idle = p.cycle(m)
        p99, worst, sample = drive(p, m, "none")
        assert all(g == m * period for g in sample)
        print(p.name, "GiB", w, "+", kv, "bytes (TP,PP,back)", p.traffic())
        print(
            "active replicas",
            min(p.dp, chains),
            "chains/active",
            m,
            "loop,period,gap ms",
            latency,
            period,
            worst,
            "stage idle",
            round(idle, 4),
            "batches/s",
            round(1000 * min(chains, p.dp) / period, 2),
        )
        for noise in ("together", "apart"):
            p99, worst, sample = drive(p, m, noise)
            print(
                noise,
                "P99,max ms",
                p99,
                worst,
                {value: sample.count(value) for value in sorted(set(sample))},
            )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--chains", type=int, choices=[2, 4], default=4)
    report(parser.parse_args().chains)
