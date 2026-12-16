"""Numerical reference for C5. Scales are dequantization multipliers.

The absmax and rounding choices here are the chapter's explicit policies.
The NV-style comparison fixes the global multiplier at 1. Inputs are small
enough that each addition and multiplication in the references is exact.
"""
from math import ceil, log2

E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def nearest_code(x, values):
    # On a tie the encoding with the even low bit wins.
    return min(range(len(values)), key=lambda code: (abs(x-values[code]), code % 2))


def e4m3_positive(bits):
    exponent, fraction = divmod(bits, 8)
    if exponent == 0:
        return fraction * 2.**-9
    return (1 + fraction / 8) * 2.**(exponent-7)


E4M3 = tuple(e4m3_positive(code) for code in range(127))  # 0x7f is NaN


def quantized_blocks(x, size, scale_format):
    reconstructed, scales = [], []
    for start in range(0, len(x), size):
        block = x[start:start+size]
        ideal = max(map(abs, block)) / 6
        if not ideal:
            scale = 1.
        elif scale_format == 'power-of-two':
            scale = 2.**ceil(log2(ideal))
        elif scale_format == 'e4m3':
            scale = E4M3[nearest_code(ideal, E4M3)]
        else:
            raise ValueError('unknown scale format')
        assert scale > 0, 'example requires a representable nonzero scale'
        scales.append(scale)
        reconstructed.extend((-1 if value < 0 else 1) * scale *
                             E2M1[nearest_code(abs(value)/scale, E2M1)] for value in block)
    return scales, reconstructed


def scale_offset(row, group, groups_per_row):
    """Packed GM offset for one 128-row panel of the Triton tutorial."""
    subpartition, lane = divmod(row, 32)
    quartet, byte = divmod(group, 4)
    assert 0 <= row < 128 and 0 <= group < groups_per_row and groups_per_row % 4 == 0
    return 512*quartet + 16*lane + 4*subpartition + byte


def verify_layout(group_size):
    groups = 128//group_size
    # Independent forward packing in the physical order of the 5-D tensor.
    packed = [(32*subpartition+lane, 4*q+byte)
              for q in range(groups//4) for lane in range(32)
              for subpartition in range(4) for byte in range(4)]
    for row in range(128):
        for k in range(128):
            group = k//group_size
            assert packed[scale_offset(row,group,groups)] == (row,group)
    print(f'block{group_size} k=40/96 SFA[9] byte offsets',
          [scale_offset(9,k//group_size,groups) for k in (40,96)],
          'SFB[5]', [scale_offset(5,k//group_size,groups) for k in (40,96)])


if __name__ == '__main__':
    signal = [1.5]*31 + [18.]
    for width, fmt, expected in [(32,'power-of-two',78.), (16,'power-of-two',70.),
                                 (16,'e4m3',64.5)]:
        scales, restored = quantized_blocks(signal, width, fmt)
        assert sum(restored) == expected
        print(width, fmt, 'scales', scales, 'dot with ones', sum(restored))
    for width in (32,16):
        verify_layout(width)
    assert 6*2 + 10*.5 == 17 and 6*.5 + 10*2 == 23
    assert nearest_code(.25,E2M1) == 0 and nearest_code(5,E2M1) == 6
