"""FP32 rounding and mask identities on explicit finite inputs."""
import math,struct

def f32(x): return struct.unpack('f',struct.pack('f',x))[0]
if __name__=='__main__':
    a,b,c=map(f32,[1e8,1,-1e8])
    print('(a+b)+c =',f32(f32(a+b)+c),'(a+c)+b =',f32(f32(a+c)+b))
    valid=[-3.,-2.,-7.]
    padded=valid+[-math.inf]
    m=max(padded);e=[math.exp(x-m) for x in padded]
    print('masked softmax max=',m,'weights=',[x/sum(e) for x in e])
    assert e[-1]==0
    print('bad max padding 0 gives max=',max(valid+[0.]))
