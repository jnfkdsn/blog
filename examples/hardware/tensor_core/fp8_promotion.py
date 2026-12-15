"""Illustrative alignment/truncation model; nonnegative, already quantized products."""
from math import floor, frexp, ldexp
from itertools import permutations


def accumulate(products, promotion_groups):
    total = partial = 0.0
    for i in range(0, len(products), 32):
        group = [partial, *products[i:i+32]]
        peak = max(group)
        step = ldexp(1.0, frexp(peak)[1]-14) if peak else 1
        partial = sum(floor(term/step)*step for term in group)
        if (i//32+1) % promotion_groups == 0:
            total += partial
            partial = 0.0
    return total+partial


if __name__ == "__main__":
    large = [16384]+[0]*31
    small = [1]*32
    for order in ([large,small,small,small],[small,small,small,large]):
        values=sum(order,[])
        print("reference",sum(values),"intervals 32/64/128",
              [accumulate(values,n) for n in (1,2,4)])
    for groups in permutations([large,small,small,small]):
        values=sum(groups,[])
        assert accumulate(values,1)==sum(values)==16480
    for m in range(128):
        for group in (0,1):
            logical=(m%32)+(m//32)*512+group*128
            col,byte=divmod(logical//128,4)
            assert (col,byte)==(m//32,group)
