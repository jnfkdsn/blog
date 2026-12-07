


def forward(self, x_1, idx_1, src_1):
    add = torch.ops.aten.add.Tensor(x_1, 1);  x_1 = None
    index_put = torch.ops.aten.index_put.default(add, [idx_1], src_1);  idx_1 = src_1 = None
    sin = torch.ops.aten.sin.default(add);  add = None
    return (index_put, sin)
    