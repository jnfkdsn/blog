"""Deliberately bypass the normal MX operand checks to probe one exponent byte."""
import json
import torch
from blocks import mm
from history import unpacked
from bench import device


def run():
    env=device(3738,256)
    assert env['sm']==[8,9]
    tests=[]
    for mode in ('mx4','mx8'):
        def operands(rows):
            t=torch.zeros((rows,512),device='cuda')
            t[:,0]=6
            if mode=='mx4':
                z=torch.zeros(rows,256,dtype=torch.uint8,device='cuda')
                z[:,0]=7  # low nibble is +6
            else:
                z=t.to(torch.float8_e4m3fn)
            s=torch.full((rows,16),127,dtype=torch.uint8,device='cuda')
            return z,s
        a,u=operands(32)
        b,v=operands(64)
        v[:,0]=247  # 2**120
        y=torch.empty((32,64),dtype=torch.float32,device='cuda')
        for byte in (0,1,2):
            u[:,0]=byte
            handle=mm[(1,)](a,b,u,v,y,mode,num_warps=4)
            expected=36.*2.**(byte-127+120)
            assert torch.all(y==y[0,0])
            obs=y[0,0].item()
            if byte:
                assert obs==expected
            asm=handle.asm['ptx'].splitlines()
            tests.append(dict(mode=mode,byte=byte,expected=expected,actual=obs,
                shift=next((s.strip() for s in asm if 'shl.b16' in s and ', 7;' in s),None),
                mma=next((s.strip().split()[0] for s in asm if s.strip().startswith('mma.sync')),None)))
    large=torch.zeros((1,32),dtype=torch.float16)
    large[0,0]=65504.
    r=unpacked(large,'channel')
    assert torch.isinf(r[0,0])
    return dict(env=env,tests=tests,fp16_overflow=bool(torch.isinf(r[0,0])))


if __name__=='__main__':
    print(json.dumps(run()))
