"""Ascend 2201 teaching model: one L0 tile per operand, four output tiles.

Run next to cube_layout.py. Counts are L1-to-L0 tile transfers (not device
cycles). GM storage is row-major and may have padding at the end of a row.
"""
from itertools import product
from cube_layout import convert, index

SIDE = 16
ORDERS = {
    "rows": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "cols": [(0, 0), (1, 0), (0, 1), (1, 1)],
    "snake": [(0, 0), (0, 1), (1, 1), (1, 0)],
    "column_snake": [(0, 0), (1, 0), (1, 1), (0, 1)],
}


def copy_to_l1(gm, shape, stride, valid_shape):
    rows, cols = shape
    nd = []
    for row, col in product(range(rows), range(cols)):
        if row < valid_shape[0] and col < valid_shape[1]:
            value = gm[row * stride + col]
            assert value is not None, "GM padding read"
            nd.append(value)
        else:
            nd.append(0)
    return convert(nd, shape, 'ND', 'NZ')


def load_tile(l1, shape, tile_row, tile_col, layout):
    tile = [0] * (SIDE * SIDE)
    for row, col in product(range(SIDE), repeat=2):
        src = index(shape, 'NZ', tile_row * SIDE + row, tile_col * SIDE + col)
        tile[index((SIDE, SIDE), layout, row, col)] = l1[src]
    return tile


def simulate(a, b, valid_k, a_stride, order, reset_every_k=False, wrong_b=False, initial_value=0):
    a1 = copy_to_l1(a, (32, 48), a_stride, (32, valid_k))
    b1 = copy_to_l1(b, (48, 32), 32, (valid_k, 32))
    d = [initial_value] * (32 * 32)
    loads, partials = [], []
    for kb in range(3):
        old_a = old_b = None
        count_a = count_b = 0
        for i, j in order:
            if old_a != i:
                a0 = load_tile(a1, (32, 48), i, kb, 'ZZ')
                old_a = i
                count_a += 1
            if old_b != j:
                b0 = load_tile(b1, (48, 32), kb, j, 'ZZ' if wrong_b else 'ZN')
                old_b = j
                count_b += 1
            for u, v in product(range(SIDE), repeat=2):
                pos = index((32, 32), 'NZ', 16 * i + u, 16 * j + v)
                if reset_every_k:
                    d[pos] = 0
                d[pos] += sum(a0[16*u+k] * b0[16*v+k] for k in range(SIDE))
        loads.append((count_a, count_b))
        partials.append(d[index((32, 32), 'NZ', 9, 7)])
    return convert(d, (32, 32), 'NZ', 'ND'), loads, partials


if __name__ == '__main__':
    for valid_k, stride in [(33, 48), (47, 64), (48, 48)]:
        a = [None] * (32 * stride)
        for m, k in product(range(32), range(valid_k)):
            a[m*stride+k] = (3*m+k) % 19 - 9
        b = [(k+3*n) % 13 - 6 for k, n in product(range(valid_k), range(32))]
        expected = [sum(a[m*stride+k]*b[k*32+n] for k in range(valid_k))
                    for m, n in product(range(32), repeat=2)]
        for name, order in ORDERS.items():
            d, counts, _ = simulate(a, b, valid_k, stride, order)
            per_slice = {"rows": (2, 4), "cols": (4, 2), "snake": (2, 3), "column_snake": (3, 2)}[name]
            assert d == expected and counts == [per_slice]*3
            print(f'K={valid_k}, stride={stride}, {name}: L0A/L0B loads per slice {counts[0]},'
                  f' {512*sum(per_slice)} bytes; {len(d)} outputs matched')
    a, b = [0]*(32*48), [0]*(48*32)
    a[9*48+2], a[9*48+18], b[2*32+7], b[18*32+7] = 3, 5, 1, 2
    for reset, wrong, expected in [(False, False, [3,13,13]), (True, False,[3,10,0]),
                                   (False, True,[0,0,0])]:
        _, _, values = simulate(a, b, 48, 48, ORDERS['rows'], reset, wrong)
        assert values == expected
        print(f'reset_each={reset}, wrong_B={wrong}: D[9,7] {values}')
    _, _, continued = simulate(a, b, 48, 48, ORDERS['rows'], initial_value=4)
    assert continued == [7, 17, 17]
    print('Existing L0C value 4:', continued)
