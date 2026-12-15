"""Offline Gluon comparison: same-layout copies and explicit cross-lane conversion."""
from pathlib import Path
import json,triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout
from triton.experimental.gluon._runtime import GluonASTSource
from triton.backends.compiler import GPUTarget

@g.jit
def copy(X,Y,N,IN:gl.constexpr,OUT:gl.constexpr):
    i=gl.arange(0,128,layout=IN)
    v=gl.load(X+i,i<N,other=0)
    v=gl.convert_layout(v,OUT)
    j=gl.arange(0,128,layout=OUT)
    gl.store(Y+j,v,j<N)

if __name__=='__main__':
    out=Path(__file__).resolve().parents[1]/'runs/course/gluon';out.mkdir(parents=True,exist_ok=True)
    a=BlockedLayout([4],[32],[1],[0]);b=BlockedLayout([1],[32],[1],[0]);rows=[]
    for name,i,o in [('contiguous',a,a),('strided',b,b),('convert',a,b)]:
        k=triton.compile(GluonASTSource(copy,{'X':'*fp32','Y':'*fp32','N':'i32','IN':'constexpr','OUT':'constexpr'},constexprs={'IN':i,'OUT':o}),target=GPUTarget('cuda',89,32),options={'num_warps':1})
        for ext in ['ttgir','ptx']: (out/f'{name}.{ext}').write_text(k.asm[ext])
        rows.append(dict(case=name,shared=k.metadata.shared,convert_layout=k.asm['ttgir'].count('ttg.convert_layout'),shuffle=k.asm['ptx'].count('shfl.sync')))
    (out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
