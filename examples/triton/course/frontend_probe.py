"""Offline specialization: same function, two constexpr block shapes."""
from pathlib import Path
import json,triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

@triton.jit
def copy(X,Y,N,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    tl.store(Y+i,tl.load(X+i,i<N,other=0),i<N)

if __name__=='__main__':
    out=Path(__file__).resolve().parents[1]/'runs/course/frontend';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for block in [128,256]:
        k=triton.compile(ASTSource(copy,{'X':'*fp32','Y':'*fp32','N':'i32','BLOCK':'constexpr'},constexprs={'BLOCK':block}),target=GPUTarget('cuda',89,32))
        (out/f'block{block}.ttir').write_text(k.asm['ttir'])
        assert f'tensor<{block}x' in k.asm['ttir']
        rows.append(dict(block=block,shared=k.metadata.shared,target='sm_89'))
    (out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
