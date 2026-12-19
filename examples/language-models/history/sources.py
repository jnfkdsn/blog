"""One decode row. Independent, finite-score reference for DeepSeek-V4.1-Flash.
Layers and positions start at 0. Only the global branch is counted.
"""


def ranked(scores, eligible, k):
    return sorted(eligible, key=lambda i: scores[i], reverse=True)[:k]


def candidates(scores, size, limit):
    assert scores and size > 0 and limit > 0
    maxima = [max(scores[i:i+size]) for i in range(0, len(scores), size)]
    maxima[-1] = float("inf")
    blocks = set(ranked(maxima, range(len(maxima)), limit))
    return blocks, [s for s in range(len(scores)) if s // size in blocks]


def main():
    for t in (512, 513, 514, 16384, 16385):
        layer20 = [-s for s in range(t)]
        blocks, eligible = candidates(layer20, 8, 2048)
        own = ranked(layer20, range(t), 512)
        print("T, global KV, blocks, kept, eligible positions, layer20 top",
              t, 3*(t//2)+t, (t+7)//8, len(blocks), len(eligible), len(own))
        assert set(own).issubset(eligible)
        if t == 16385:
            assert 2048 in blocks and 2047 not in blocks
            layer24 = layer20.copy()
            layer24[16376] = 2
            layer24[16384] = 1
            restricted = ranked(layer24, eligible, 512)
            print("layer24 best without / with candidate mask", layer24.index(max(layer24)), restricted[0])
            assert restricted[0] == 16384
    # Small example for the diagram. A fresh position can be outside layer 20's own top two.
    a, b = [9, 2, 7, 6, 5, 4, 1], [1, 8, 3, 7, 10, 2, 6]
    own = ranked(a, range(len(a)), 2)
    assert own == [0, 2]
    for limit, expected in [(2, [1, 6]), (3, [1, 3]), (4, [4, 1])]:
        blocks, pos = candidates(a, 2, limit)
        chosen = ranked(b, pos, 2)
        print("source, blocks, later unrestricted, later restricted",
              own, sorted(blocks), ranked(b, range(len(b)), 2), chosen)
        assert chosen == expected
        assert set(own).issubset(pos) == (limit >= 3)


if __name__ == "__main__":
    main()
