"""Pure Python. Bit patterns, signed offset, group tails and two scale layouts."""
from bisect import bisect_left
from math import ceil, copysign, inf, isfinite, nextafter
from struct import pack,unpack


def half(bits):
    return unpack('<e',pack('<H',bits))[0]


def fragment(word):
    out=[]
    for j in (0,16):
        a=(word>>j)&255
        out.append(half(0x6400 | (a&15))-half(0x6408))
        out.append(half(0x6400 | (a&240))*half(0x2c00)+half(0xd480))
    # Two half2 instructions process both 16-bit halves in parallel.
    return out[::2]+out[1::2]


def source(lane,tile):
    # Return the (K,N) coordinates packed in one Marlin word.
    r=2*(lane%4)
    c=lane//4+16*tile
    return [(r+delta+i,c+offset) for i in (0,1) for offset in (0,8) for delta in (0,8)]


def affine(xs,g):
    groups=[]
    for start in range(0,len(xs),g):
        x=xs[start:start+g]
        lo,hi=min(min(x),0),max(max(x),0)
        s=(hi-lo)/15 if hi>lo else 1.
        zero=round(-lo/s)
        codes=[min(15,max(0,round(v/s)+zero)) for v in x]
        if len(codes)%2:
            codes.append(zero)
        groups.append((s,zero,bytes(a | b<<4 for a,b in zip(codes[::2],codes[1::2]))))
    return groups


def scale_offset(i,g,k):
    return ((((i//128*ceil(k/64)+g//4)*32+i%32)*4+i%128//32)*4+g%4)


GRID = (0., .5, 1., 1.5, 2., 3., 4., 6.)
MIDPOINTS = tuple((a+b)/2 for a,b in zip(GRID, GRID[1:]))


def e2(x):
    """Finite input, saturating E2M1, nearest with ties to even."""
    if not isfinite(x):
        raise ValueError("finite input required")
    a = min(abs(x), GRID[-1])
    i = bisect_left(MIDPOINTS, a)
    if i < len(MIDPOINTS) and a == MIDPOINTS[i] and i % 2:
        i += 1
    return i | (8 if copysign(1., x) < 0 else 0), copysign(GRID[i], x)


def check_e2():
    def check(a, i):
        for sign, bit in ((1., 0), (-1., 8)):
            code, value = e2(sign*a)
            assert code == i | bit
            assert value == GRID[i]*sign and copysign(1., value) == sign

    for i, a in enumerate(GRID):
        check(a, i)
    for i, mid in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)):
        check(nextafter(mid, 0.), i)
        check(mid, (0, 2, 2, 4, 4, 6, 6)[i])
        check(nextafter(mid, inf), i+1)
    for a in (nextafter(6., inf), 2.**60, nextafter(inf, 0.)):
        check(a, 7)
    for x in (inf, -inf, float("nan")):
        try:
            e2(x)
        except ValueError:
            continue
        raise AssertionError("nonfinite input")


def run():
    check_e2()
    for s,z,b in affine([-2,-.5,1,5.5,-1,2,6.5],4):
        print('affine',s,z,b.hex(' '))
    assert len(set(p for i in range(32) for t in range(4) for p in source(i,t)))==1024
    print('lane 0',source(0,0))
    for w in range(65536):
        assert fragment(w|(w<<16))==[w%16-8]*2+[w//16%16-8]*2
    word=0x76543210
    print(hex(word),fragment(word),fragment(word>>8))
    print('int32 nonnegative products',[(p,(2**31-1)//p**2) for p in [127,128]])
    for x in (.25,.75,1.25,1.75,2.5,3.5,5.,7.):
        print('E2M1',x,e2(x))
    assert len({scale_offset(i,g,128) for i in range(256) for g in range(8)})==2048
    print('NV scale',scale_offset(35,5,128))
    for n in [1,32,33,64]:
        print('TileKernels plain and padded FP32 elements',n*4,ceil(n/4)*4*4)


if __name__=='__main__':
    run()
