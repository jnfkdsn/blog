"""Count full prefixes of eight short reports. Python standard library only."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import prod

REPORTS = ["下雨了"] * 3 + ["下雨"] + ["下雪了"] * 2 + ["大雨天"] * 2
EOS, BOS = "止", "始"  # For this alphabet only. These are reserved symbols.
OUTPUT = "下雨雪了大天" + EOS
INPUT = OUTPUT + BOS
ID = {token: i for i, token in enumerate(INPUT)}


def observations(text):
    """The empty prefix is available at the start marker."""
    for i, target in enumerate(text + EOS):
        yield text[:i], target


def prefix_counts(texts):
    rows = defaultdict(Counter)
    for text in texts:
        for prefix, target in observations(text):
            rows[prefix][target] += 1
    return dict(rows)


COUNTS = prefix_counts(REPORTS)


def prob(prefix, target, alpha=0):
    row = COUNTS.get(prefix, {})
    if target not in OUTPUT or len(target) != 1 or alpha < 0:
        raise ValueError("one output symbol and non-negative smoothing required")
    alpha = F(alpha)
    total = sum(row.values()) + len(OUTPUT) * alpha
    if not total:
        raise ValueError("unseen prefix without a fallback")
    return F(row.get(target, 0) + alpha, total)


def path(text, stop=True):
    if any(c not in OUTPUT[:-1] for c in text):
        raise ValueError("only ordinary characters belong in a report")
    factors = []
    for prefix, target in observations(text):
        if target == EOS and not stop:
            break
        factors.append(prob(prefix, target))
        if not factors[-1]:
            break
    return prod(factors, start=F(1))


if __name__ == "__main__":
    for prefix, row in COUNTS.items():
        print(prefix or BOS, dict(row), {t: str(prob(prefix, t)) for t in row})
    for text, times in Counter(REPORTS).items():
        assert path(text) == F(times, len(REPORTS))
    assert sum(path(r) for r in set(REPORTS)) == 1
    for invalid in ["下雨止天", "始下雨", "晴"]:
        try:
            path(invalid, stop=False)
        except ValueError:
            continue
        raise AssertionError(invalid)
    assert path("下雨", stop=False) == F(1, 2)
    assert path("下雨") == F(1, 8)
    assert path("下雨了") == F(3, 8)
    print("prefix / finished", path("下雨", False), path("下雨"))
    assert prob("下雨", "天", 1) == F(1, 11)
    assert prob("下雨天", EOS, 1) == F(1, 7)
    print("smoothed", prob("下雨", "天", 1), prob("下雨天", EOS, 1))
    # At decision k, stop with probability 1/(k+1)^2.
    survival = F(1)
    for k in range(1, 1001):
        survival *= 1 - F(1, (k + 1)**2)
        assert survival == F(k + 2, 2 * (k + 1))
    print("still running at 1000", survival)
