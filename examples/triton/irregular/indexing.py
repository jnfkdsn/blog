"""Executable gather/scatter coordinate and gradient checks (CPU FP64)."""
import argparse
import json
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'runs/irregular/indexing.json')
    args=p.parse_args()
    x=torch.arange(12,dtype=torch.float64).reshape(3,4)
    columns=torch.tensor([[3,0],[1,1],[0,2]])
    y=torch.gather(x,1,columns)
    assert y.tolist()==[[3.,0.],[5.,5.],[8.,10.]]
    rows=torch.tensor([2,0,2])
    selected=x.index_select(0,rows)
    assert selected.tolist()==[[8.,9.,10.,11.],[0.,1.,2.,3.],[8.,9.,10.,11.]]
    z=torch.zeros_like(x).index_add(0,rows,torch.ones_like(selected))
    assert z.tolist()==[[1.]*4,[0.]*4,[2.]*4]
    leaf=x.clone().requires_grad_()
    torch.gather(leaf,1,columns).sum().backward()
    expected=torch.zeros_like(x).scatter_add(1,columns,torch.ones_like(y))
    torch.testing.assert_close(leaf.grad,expected,rtol=0,atol=0)
    # G and G^T: dot(Gx,v) == dot(x,G^Tv), including duplicate indices.
    v=torch.tensor([[2.,3.],[5.,7.],[11.,13.]],dtype=torch.float64)
    lhs=(y*v).sum()
    rhs=(x*torch.zeros_like(x).scatter_add(1,columns,v)).sum()
    torch.testing.assert_close(lhs,rhs,rtol=0,atol=0)
    perm=torch.tensor([2,0,1]); inverse=torch.empty_like(perm)
    inverse[perm]=torch.arange(3)
    torch.testing.assert_close(x[perm][inverse],x,rtol=0,atol=0)
    # Check coordinates with independent Python indexing for each dimension.
    cube=torch.arange(2*3*4,dtype=torch.float64).reshape(2,3,4)
    checks=0
    for axis in range(3):
        shape=list(cube.shape); shape[axis]=2
        generator=torch.Generator().manual_seed(30+axis)
        index=torch.randint(cube.shape[axis],shape,generator=generator)
        actual=cube.gather(axis,index)
        import itertools
        for out_coord in itertools.product(*(range(n) for n in shape)):
            src=list(out_coord); src[axis]=int(index[out_coord])
            assert actual[out_coord]==cube[tuple(src)]; checks+=1
    report=dict(torch=torch.__version__,device='cpu',column_gather=y.tolist(),
                row_gather=selected.tolist(),row_scatter_add=z.tolist(),
                gather_gradient=leaf.grad.tolist(),adjoint_dot=lhs.item(),
                permutation=perm.tolist(),inverse=inverse.tolist(),
                coordinate_checks=checks,duplicate_overwrite='not executed: no deterministic contract')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
