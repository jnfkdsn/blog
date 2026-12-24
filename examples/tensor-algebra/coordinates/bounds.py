"""区分生成式的值、表的域和实际访问。拒绝非法请求，不做越界读取。"""
import argparse
from collections import Counter


def load(x, j, log):
    log.append(j)
    if not 0 <= j < len(x):
        raise IndexError(j)
    return x[j]


def shift(x, log):
    return [load(x, i - 1, log) if i > 0 else 0 for i in range(len(x))]


def eager_shift(x, log):
    result = []
    for i in range(len(x)):
        value = load(x, i - 1, log)
        result.append(value if i > 0 else 0)
    return result


def windows(x, step, dilation, pad):
    if step < 1 or dilation < 1 or pad < 0:
        raise ValueError("步长和膨胀应为正整数，左填充非负")
    reads, indices, values = [], [], []
    for t in range(3):
        row = [t*step + r*dilation - pad for r in range(3)]
        indices.append(row)
        values.append([load(x, j, reads) if 0 <= j < len(x) else 0 for j in row])
    return indices, values, Counter(reads)


def demo():
    parser = argparse.ArgumentParser(description="三个三项窗口，越界给零。")
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--dilation", type=int, default=2)
    parser.add_argument("--pad", type=int, default=2)
    args = parser.parse_args()
    if min(args.step, args.dilation) < 1 or args.pad < 0:
        parser.error("步长和膨胀至少为 1，左填充非负")

    def b(j):
        return 7

    table = [b(j) for j in range(3)]
    log = []
    print("table with zero padding", shift(table, log), "loads", log)
    print("unguarded b", [b(i-1) for i in range(len(table))])
    print("guarded b", [b(i-1) if i > 0 else 0 for i in range(len(table))])
    log = []
    try:
        eager_shift(table, log)
    except IndexError as error:
        print("load before guard: refused", error.args[0], "requests", log)

    x = [3, 13, 5, 17, 7, 19, 11, 23, 29]
    indices, rows, count = windows(x, args.step, args.dilation, args.pad)
    print("signal", x)
    for ids, row in zip(indices, rows):
        print(ids, "->", row, "sum", sum(row))
    print("multiplicities", dict(sorted(count.items())))
    print("padding", 9 - count.total(), "reads", count.total(), "distinct", len(count))
    print("cover width", max(count) - min(count) + 1 if count else 0)
    print("sum once", sum(x[j] for j in count))
    print("sum with multiplicity", sum(x[j]*n for j, n in count.items()))
    print("sum by rows", sum(map(sum, rows)))


if __name__ == "__main__":
    demo()
