from math import exp
from struct import pack, unpack


def round_to(x, dtype):
    return unpack(dtype,pack(dtype,x))[0]


def repeats(n, element_bytes):
    per_block=32//element_bytes
    width=8*per_block
    return [[32*(8*r+b)+element_bytes*lane
             for b in range(8) for lane in range(per_block)
             if r*width+b*per_block+lane<n] for r in range((n+width-1)//width)]


def storage(n, rows, depth):
    align=lambda v:(v+31)//32*32
    return 512+rows*(depth*align(n*2)+align(n*4))


if __name__=='__main__':
    for n in (1,63,64,65,127,128,129,130,256,257):
        for width in (2,4):
            actual=sum(repeats(n,width),[])
            assert actual==list(range(0,n*width,width))
        for offset in (0,500,-500):
            x=[round_to(offset+(i%17-9)/8,'e') for i in range(n)]
            m=max(x)
            weights=[round_to(exp(v-m),'f') for v in x]
            total=0
            for w in weights: total=round_to(total+w,'f')
            result=[round_to(w/total,'e') for w in weights]
            reference_weights=[exp(v-m) for v in x]
            reference_total=sum(reference_weights)
            ref=[weight/reference_total for weight in reference_weights]
            assert max(abs(a-b) for a,b in zip(result,ref))<0.0003
    for r,d in [(2,1),(3,1),(2,2),(3,2)]:
        print(r,d,storage(130,r,d))
