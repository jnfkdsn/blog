"""New synthetic arrivals for local experiments. No model or timing data."""

import argparse
import json
from random import Random


def plan(seed, waves=8):
    rng = Random(seed)
    at = 0
    rows = []

    def prompt(n):
        # Plain vocabulary, not chat templates or customer data.
        return [rng.randrange(500, 50000) for _ in range(n)]

    for i in range(waves):
        prefix = prompt(rng.choice([16, 32, 64, 96]))
        sources = [
            ("source", 0, prefix + prompt(rng.randrange(2, 18))),
            ("independent", rng.randint(0, 15), prompt(rng.randint(32, 97))),
            ("long", rng.randint(0, 24), prompt(rng.randint(193, 640))),
            ("related", rng.randint(4, 110), prefix + prompt(rng.randint(2, 31))),
        ]
        for kind, delay, tokens in sources:
            rows.append(
                dict(
                    case=f"new-{i}-{kind}",
                    kind=kind,
                    at=at + delay,
                    ids=tokens,
                    n=rng.randint(3, 15),
                )
            )
        at += rng.choice([130, 290, 500])
    return sorted(rows, key=lambda row: row["at"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--waves", type=int, choices=range(1, 33), default=8, metavar="1..32"
    )
    a = p.parse_args()
    print(json.dumps(plan(a.seed, a.waves)))
