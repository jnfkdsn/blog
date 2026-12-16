"""A character-level BPE example with no normalization or pre-tokenization."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from reports import ID, REPORTS, EOS

TRAIN = ["雨天"] * 5 + ["下雨"] * 4 + ["下雨天"]
RULES = [("雨", "天"), ("下", "雨")]
VOCAB = {**ID, "雨天": 8, "下雨": 9}


def merge(parts, pair):
    result = []
    i = 0
    while i < len(parts):
        if tuple(parts[i:i+2]) == pair:
            result.append("".join(pair))
            i += 2
        else:
            result.append(parts[i])
            i += 1
    return result


def learn(texts, steps):
    docs = [list(text) for text in texts]
    rules = []
    for _ in range(steps):
        counts = Counter(p for d in docs for p in zip(d, d[1:]))
        if not counts:
            break
        # Lexicographic tie break. No tie for the winner in this corpus.
        best = min(counts, key=lambda p: (-counts[p], p))
        rules.append(best)
        print(dict(counts), "=>", best)
        docs = [merge(d, best) for d in docs]
    return rules


def encode(text, rules=RULES):
    if any(c not in "下雨雪了大天" for c in text):
        raise ValueError("unknown character")
    parts = list(text)
    # Rules here are the ordered output of learn, or their two-rule swap.
    for pair in rules:
        parts = merge(parts, pair)
    return parts


def inputs():
    for size in range(1, 6):
        for chars in product("下雨天", repeat=size):
            yield "".join(chars)


if __name__ == "__main__":
    assert learn(TRAIN, 2) == RULES
    assert merge(list("雨雨雨"), ("雨", "雨")) == ["雨雨", "雨"]
    for order in [RULES, RULES[::-1]]:
        for text in ["下雨", "下雨天", "下雨天雨天"]:
            parts = encode(text, order)
            print(text, parts, [VOCAB[s] for s in parts])
        assert all("".join(encode(t, order)) == t for t in inputs())
    assert encode("下雨天") == ["下", "雨天"]
    assert encode("下雨天", RULES[::-1]) == ["下雨", "天"]
    # Refit whole-prefix counts to the original corpus after tokenizing.
    encoded = [encode(t) + [EOS] for t in REPORTS]
    gold = encode("下雨了") + [EOS]
    remaining = encoded
    score = F(1)
    for i, target in enumerate(gold):
        matches = [row for row in remaining if row[i] == target]
        score *= F(len(matches), len(remaining))
        remaining = matches
    assert [VOCAB[s] for s in gold] == [9, 3, 6] and score == F(3, 8)
    print("recount BPE", gold, score)
    print("utf-8", "雨".encode().hex(" "))
    # A separate toy generator with two paths to the same decoded text.
    canonical = F(1, 2) * F(1, 2)
    split = F(1, 4) * F(1, 2) * F(1, 2)
    print("canonical / split / text", canonical, split, canonical + split)
