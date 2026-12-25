"""One row per decision. The input to row zero is the pending token.
The caller owns request identity, probabilities, KV and random streams.
"""
from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True)
class Commit:
    tokens: tuple
    accepted: int
    reason: str

    @property
    def keep(self):
        # One input row for the pending token, then one per accepted candidate.
        return 1 + self.accepted

    @property
    def pending(self):
        return None if self.reason in ("eos", "limit") else self.tokens[-1]


def check(p):
    if not p or any(v < 0 or not isfinite(v) for v in p.values()):
        raise ValueError("invalid probability")
    if abs(fsum(p.values()) - 1) > 1e-12:
        raise ValueError("unnormalized row")


def sample(weights, rng):
    """Positive, possibly unnormalized mass. Visit tokens in dictionary order."""
    if any(w < 0 or not isfinite(w) for w in weights.values()):
        raise ValueError("invalid mass")
    total = fsum(weights.values())
    if total <= 0:
        raise ValueError("empty support")
    u, acc = rng.random() * total, 0.
    for x, w in weights.items():
        if w > 0:
            last = x
            acc += w
            if u < acc:
                return x
    return last


def correct(x, q, p, rng):
    """x must already be drawn from q. Use fresh randomness for both tests."""
    check(p)
    check(q)
    if q.get(x, 0) <= 0:
        raise ValueError("proposal outside draft support")
    if rng.random() < min(1., p.get(x, 0)/q[x]):
        return x, True
    return sample({j:max(0., v-q.get(j, 0.)) for j,v in p.items()}, rng), False


def verify(draft, target, limit, eos=None, *, proposal=None, rng=None):
    """Greedy: target is a list of argmax IDs. Sampling: both sets of rows are PMFs.
    The caller supplies K+1 target rows even when the last ones go unused.
    """
    if limit < 1 or len(target) != len(draft)+1:
        raise ValueError("invalid remaining budget or row alignment")
    random = proposal is not None
    if random and (rng is None or len(proposal) != len(draft)):
        raise ValueError("missing proposal information")
    out = []
    accepted = 0
    for i, row in enumerate(target):
        if i == len(draft):
            if random:
                check(row)
            x = sample(row, rng) if random else row
            reason = "bonus"
        else:
            if random:
                x, ok = correct(draft[i], proposal[i], row, rng)
            else:
                x, ok = row, row == draft[i]
            accepted += int(ok)
            reason = "continue" if ok else "replace"
        out.append(x)
        if x in (eos if isinstance(eos, tuple) else (eos,)):
            reason = "eos"
        elif len(out) == limit:
            reason = "limit"
        if reason != "continue":
            return Commit(tuple(out), accepted, reason)
    raise AssertionError("unreachable")
