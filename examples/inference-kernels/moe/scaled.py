"""One SM89 FP8 experiment. Logical grouped scales, not DeepGEMM storage."""
import json
from pathlib import Path
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'history'))
from timing import device


@triton.jit
def dots(X, W, SX, SW, JOBS, Y, N:tl.constexpr, LATE:tl.constexpr):
    j = tl.program_id(0)
    task = JOBS + j*3
    e, first, valid = tl.load(task), tl.load(task+1), tl.load(task+2)
    i = tl.arange(0,16)
    row = first + i
    col = tl.program_id(1)*64 + tl.arange(0,64)
    acc = tl.zeros([16,64],tl.float32)
    for g in tl.static_range(2):
        k = g*128 + tl.arange(0,128)
        x = tl.load(X+row[:,None]*256+k[None,:], i[:,None]<valid, 0.)
        w = tl.load(W+(e*N+col[None,:])*256+k[:,None])
        partial = tl.dot(x,w,out_dtype=tl.float32)
        sx = tl.load(SX+row*2+g,i<valid,0.)
        sw = tl.load(SW+(e*2+col//128)*2+g)
        if LATE:
            acc += partial
            if g == 1:
                acc *= sx[:,None] * sw[None,:]
        else:
            acc += partial * (sx[:,None] * sw[None,:])
    tl.store(Y+row[:,None]*N+col[None,:],acc,i[:,None]<valid)


def quant(x, dims):
    a = x.abs().amax(dims,keepdim=True)
    s = torch.where(a>0,a/448,1.)
    q = (x/s).clamp(-448,448).to(torch.float8_e4m3fn)
    return q.contiguous(),s.contiguous()


def run():
    torch.manual_seed(970)
    rows = [17,0,3,12]
    tasks, off = [], 0
    for e,m in enumerate(rows):
        tasks.extend([e,off+i,min(16,m-i)] for i in range(0,m,16))
        off += m
    jobs = torch.tensor(tasks,dtype=torch.int,device='cuda')
    x = torch.randn(off,2,128,device='cuda')
    x[:,0] *= 5
    x[0,1].zero_()
    w = torch.randn(4,2,128,2,128,device='cuda')
    w[1].fill_(float('nan'))  # no jobs for expert 1
    w[:,1,:,1] *= .125
    a,sa = quant(x,-1)
    b,sb = quant(w,(2,4))

    def gold(x,w):
        return torch.cat([z @ v.T for z,v in zip(x.flatten(1).double().split(rows),
                                                w.reshape(4,256,256).double())])
    origin = gold(x,w)
    decoded = gold(a.double()*sa,b.double()*sb)
    def error(y,ref):
        return ((y-ref).norm()/ref.norm()).item()
    out = dict(rows=rows, tasks=tasks, quant_rel=error(decoded,origin), scales_x=sa[1,:,0].tolist(),
               scales_w=sb[0,:,0,:,0].tolist())
    for late in [False, True]:
        y = torch.full((off,256),float('nan'),device='cuda')
        program = dots[(len(tasks),4)](a,b,sa,sb,jobs,y,256,late)
        assert torch.isfinite(y).all()
        rel = error(y,decoded)
        if not late:
            out["ptx"] = sorted({line.strip().split()[0] for line in program.asm['ptx'].splitlines()
                                 if 'mma.sync' in line})
            assert rel < .005 and any('e4m3' in s for s in out["ptx"])
        else:
            assert rel > .1
        out["late" if late else "per_group"] = dict(rel_decoded=rel,rel_origin=error(y,origin),
                                                    row1=[y[1,i].item() for i in (0,128)])
    return out


if __name__ == "__main__":
    print(json.dumps(dict(env=device(384), triton=triton.__version__, data=run())))
