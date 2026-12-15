"""Small exact coordinate models; these are not Triton's implementation."""
from collections import Counter

def blocked(warp,lane,slot):
    return warp*4+lane//8,2*(lane%8)+slot

def main():
    owners={blocked(w,l,s):(w,l,s) for w in range(2) for l in range(32) for s in range(2)}
    assert set(owners)=={(i,j) for i in range(8) for j in range(16)}
    print('Blocked [8,16], entries=(warp,lane,slot)')
    for i in range(8): print(i,[owners[i,j] for j in range(16)])
    a={2*l+s:(l,s) for l in range(4) for s in range(2)}
    print('Linear target B lane/slot → source A lane/slot')
    for l in range(4):
        for s in range(2): print((l,s),'→',a[l+4*s])
    assert a[1+4]==(2,1)
    for label,banks in [('stride32',[(r*32)%32 for r in range(32)]),
                        ('stride33',[(r*33)%32 for r in range(32)]),
                        ('xor',[(0^r)%32 for r in range(32)])]:
        print(label,'banks=',banks,'max distinct-address accesses/bank=',max(Counter(banks).values()))
def mma_fragments():
    a={};b={};c={}
    for lane in range(32):
        g,t=divmod(lane,4)
        for i in range(8): a[lane,i]=(g+8*((i//2)%2),2*t+i%2+8*(i//4))
        for i in range(4):
            b[lane,i]=(2*t+i%2+8*(i//2),g)
            c[lane,i]=(g+8*(i//2),2*t+i%2)
    assert set(a.values())=={(m,k) for m in range(16) for k in range(16)}
    assert set(b.values())=={(k,n) for k in range(16) for n in range(8)}
    assert set(c.values())=={(m,n) for m in range(16) for n in range(8)}
    print('mma m16n8k16 lane5 A/B/C:',[a[5,i] for i in range(8)],[b[5,i] for i in range(4)],[c[5,i] for i in range(4)])

if __name__=='__main__':
    main()
    mma_fragments()
