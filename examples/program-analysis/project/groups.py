"""Whole-vector alternatives, not lane-wise selection. Widths are powers of two."""
from math import gcd


def starts(xs,c):
    if not xs or c<1 or c&(c-1) or len(xs)%c:
        raise ValueError("incomplete groups")
    for i,x in enumerate(xs):
        if x!=xs[i-i%c]+i%c:
            raise ValueError("not consecutive")
    return xs[::c]


def merge(c,d,e,f):
    g = gcd(c,e)
    return g, gcd(d,f) if c==e else gcd(gcd(d,f),g)


def inspect(xs,c,base,stride,row,n,mask,width=4):
    """One row of n elements at a byte base, stride in elements."""
    if isinstance(mask,str):
        if any(c not in "01" for c in mask):
            raise ValueError("binary mask expected")
        mask = tuple(c=="1" for c in mask)
    else:
        mask = tuple(mask)
        if any(type(c) not in (bool,int) or c not in (0,1) for c in mask):
            raise ValueError("use a binary string or a sequence of booleans or bits")
    if len(mask)!=len(xs) or n<0 or width<=0 or row<0:
        raise ValueError
    result = []
    for j,x in enumerate(starts(xs,c)):
        p = base+(row*stride+x)*width
        group = mask[j*c:j*c+c]
        result.append((x,p,p%(c*width)==0,0<=x and x+c<=n,all(group)))
    return result


def report():
    a,b = [0,1,4,5],[16,17,18,19]
    print("old",starts(a,2),starts(b,4))
    c,d = merge(2,4,4,16)
    print("common",c,d,"starts",starts(a,c),starts(b,c))
    print("wrong divisor 4 fails at",[x for x in starts(a,c)+starts(b,c) if x%4])
    for base,stride,row,n,mask in [(0,20,0,20,"1111"),(4,20,0,20,"1111"),
                                  (0,21,1,20,"1111"),(0,20,0,19,"1110"),
                                  (0,20,0,20,"1101")]:
        print(base,stride,row,n,mask,inspect(b,c,base,stride,row,n,mask))


if __name__=="__main__":
    report()
