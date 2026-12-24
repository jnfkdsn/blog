"""枚举坐标，分别执行两次取值和复合取值。只用 Python 标准库。"""
from itertools import zip_longest


def coordinates(shape):
    points = [()]
    for n in shape:
        if type(n) is not int or n < 0:
            raise ValueError("轴长应为非负整数")
        points = [p + (i,) for p in points for i in range(n)]
    return points


def broadcast(left, right):
    axes = []
    for a, b in zip_longest(reversed(left), reversed(right), fillvalue=1):
        if a == b or b == 1:
            axes.append(a)
        elif a == 1:
            axes.append(b)
        else:
            raise ValueError(f"轴长 {a} 和 {b} 不相容")
    return tuple(reversed(axes))


def transpose_slice(x, times, sensors):
    """先实际建立转置表，再用切片取奇数时刻。值也可以是原始坐标。"""
    y = {(s, t): x[t, s] for t, s in coordinates((times, sensors))}
    return {(s, j): y[s, t] for s in range(sensors)
            for j, t in enumerate(list(range(times))[1::2])}


def direct(x, times, sensors, start=1):
    # 固定输出形状。start=0 故意读错时刻，仍然不会越界。
    return {(s, j): x[start + 2*j, s]
            for s, j in coordinates((sensors, times // 2))}


def demo():
    for shape in [(), (1,), (0,), (0, 3), (2, 0), (2, 3)]:
        locations = coordinates(shape)
        print("shape", shape, "coordinates", locations)
        if len(shape) == 2:
            m, n = shape
            x = dict.fromkeys(locations, 1)
            print("  sum rows", [sum(x[i, j] for j in range(n)) for i in range(m)])

    sources = {p: p for p in coordinates((4, 3))}
    z = transpose_slice(sources, 4, 3)
    assert z == direct(sources, 4, 3)
    for (s, j), (t, col) in z.items():
        print(f"Z[{s},{j}] <- Y[{s},{t}] <- X[{t},{col}] = {10*t+col}")

    for label, x in [("all 7", dict.fromkeys(sources, 7)), ("source", sources)]:
        same = transpose_slice(x, 4, 3) == direct(x, 4, 3, start=0)
        print("wrong slice matches", label, same)

    for left, right in [((2, 1), (3,)), ((0, 2), (1, 2)), ((0, 2), (0, 3))]:
        try:
            out = broadcast(left, right)
        except ValueError:
            out = "incompatible"
        print(left, right, "->", out)


if __name__ == "__main__":
    demo()
