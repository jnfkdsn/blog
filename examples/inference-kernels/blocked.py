"""Compare Triton layouts. Optional --dump keeps compiler output under runs/."""
import argparse
import re
import torch
import triton
import triton.language as tl
from runner import fixture, HERE
from layout import sectors


def row_sum(x, lengths, stride, result):
    row = tl.program_id(0)
    col = tl.arange(0, 256)
    width = tl.load(lengths + row)
    values = tl.load(x + row * stride + col, col < width, other=0.)
    tl.store(result + row, tl.sum(values, axis=0))


default = triton.jit(row_sum)
generic = triton.jit(row_sum, do_not_specialize_on_alignment=["x", "stride"])


def compare(dump=False):
    print(torch.cuda.get_device_name(),torch.__version__,triton.__version__)
    print("offset stride warps variant group shared_B regs/thread last_row_mod32 scalar_sector_model")
    for off, stride in [(0,256),(1,256),(1,257)]:
        x, n, ref = fixture(off,stride)
        # Negative control: different values on every row. Two rows still pass!
        wrong = torch.stack([x[-1,:j].sum() for j in n.tolist()])
        assert (wrong!=ref).sum().item()==6
        for w in (1,4):
            for variant, kernel in [("default",default),("generic",generic)]:
                y = torch.full_like(ref,torch.nan)
                built = kernel[(len(n),)](x,n,stride,y,num_warps=w)
                assert torch.equal(y,ref)
                if dump:
                    folder=HERE/"runs"/f"o{off}_s{stride}_w{w}_{variant}"
                    folder.mkdir(exist_ok=True,parents=True)
                    for key in ("ptx","ttgir"):
                        (folder/f"row.{key}").write_text(built.asm[key])
                    (folder/"row.cubin").write_bytes(built.asm["cubin"])
                match=re.search(r"sizePerThread = \[(\d+)\]",built.asm["ttgir"])
                g=int(match[1]) if match else None
                pos=x[-1].data_ptr()%32
                # This is a *model*. Inspect the load layout and SASS before using it.
                model=(sectors(256,pos//4,w,g) if g in (1,2,4) and
                       built.asm['ptx'].count("ld.global.b32")==1+256//(32*w) else None)
                print(off,stride,w,variant,g,built.metadata.shared,built.n_regs,pos,model)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--dump",action="store_true")
    compare(parser.parse_args().dump)
