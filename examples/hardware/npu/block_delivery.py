"""Compare two-K-block reference outputs and attention normalization across blocks."""
from math import exp, log, isclose


def a(m,k):
    return (-3 if k==2 else 4 if k==130 else 0) + (m%3 if k==11 else 0)


def b(k,n):
    return (2 if k in (2,130) else n%4 if k==11 else 0)


def partial(m,n,start):
    return sum(a(m,k)*b(k,n) for k in range(start,start+128))


def online(blocks):
    m,total,num=-float('inf'),0.,0.
    for block in blocks:
        new=max(m,max(s for s,_ in block))
        old_weight=exp(m-new)
        total=total*old_weight+sum(exp(s-new) for s,_ in block)
        num=num*old_weight+sum(exp(s-new)*v for s,v in block)
        m=new
    return num/total


if __name__=='__main__':
    for m in range(128):
        for n in range(128):
            x,y=partial(m,n,0),partial(m,n,128)
            assert max(0,x+y+1)==3+m%3*(n%4)
    assert (partial(9,5,0),partial(9,5,128))==(-6,8)
    for blocks in [[[(0,1),(0,3)],[(log(4),5)]],[[(log(4),5)],[(0,1),(0,3)]]]:
        assert isclose(online(blocks),4.)
    print('16384 outputs; D[9,5]: -6 -> 2 -> 3; both attention block orders: 4')
