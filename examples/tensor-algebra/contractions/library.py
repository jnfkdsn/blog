"""PyTorch CPU comparison. Keep integer arithmetic separate from linear pullbacks."""
import torch
from terms import A, B, W, trace

e = torch.einsum
x = torch.arange(1, 13).reshape(2, 2, 3)
s = torch.tensor([[1, 2, 3]])
for expr in ['...ij,...ij->...i', '...ij,...ij->i', '...ij,...ij', '...ij,...ij->', '...ji']:
    y = e(expr, x, s) if ',' in expr else e(expr, x)
    print(expr, y.tolist())
v = x.transpose(1, 2).contiguous().transpose(1, 2)
assert not v.is_contiguous()
assert torch.equal(e('...ij,...ij->...i', v, s), (x*s).sum(-1))
print('strides', v.stride(), 'empty broadcast', e('i,i->i', torch.empty(0), torch.ones(1)).tolist())
try:
    e('ii->i', s)
except RuntimeError:
    print('diagonal rejected')
else:
    raise AssertionError('expected unequal axes to fail')

a, b, w = map(torch.tensor, (A, B, W))
raw = e('ij,jk,j->ik', a, b, w)
assert (raw+10).flatten().tolist() == trace(A, B, W, 2, 10)
print('raw', raw.tolist(), 'seeded', (raw+10).tolist())
a, b, w = [t.double().requires_grad_() for t in (a, b, w)]
z = torch.tensor([[1., -1.], [2., 0.]], dtype=torch.float64)
y = e('ij,jk,j->ik', a, b, w)
observed = ((10+y)*z).sum()
print('constant', (10*z).sum().item(), 'linear', (z*y).sum().item(), 'full', observed.item())
observed.backward()
for name, t, pulled in [('A', a, e('ik,jk,j->ij', z, b, w)),
                        ('B', b, e('ik,ij,j->jk', z, a, w)),
                        ('w', w, e('ik,ij,jk->j', z, a, b))]:
    assert torch.equal(t.grad, pulled)
    assert (pulled*t).sum() == (z*y).sum()
    print(name, t.grad.tolist(), 'pair', (t.grad*t).sum().item())

for width in [3, 0]:
    t = torch.tensor([[[2.], [7.]], [[8.], [3.]]], dtype=torch.float64, requires_grad=True)
    b = torch.arange(1, 1+2*width, dtype=t.dtype).reshape(2, width)
    y = e('iik,ik->i', t, b)
    y.backward(torch.tensor([1., -2.], dtype=t.dtype))
    assert torch.equal(y, torch.tensor([2., 3.], dtype=t.dtype)*b.sum(1))
    expected = torch.diag(torch.tensor([1., -2.], dtype=t.dtype)*b.sum(1))
    assert torch.equal(t.grad[:, :, 0], expected)
    print('width', width, 'y', y.tolist(), 'grad T[:,:,0]', t.grad[:, :, 0].tolist())
