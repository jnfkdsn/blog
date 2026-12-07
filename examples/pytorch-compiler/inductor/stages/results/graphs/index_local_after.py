


def forward(self, x_1, idx_1, src_1):
    add = torch.ops.aten.add.Tensor(x_1, 1);  x_1 = None
    index_put = torch.ops.aten.index_put_.default(add, [idx_1], src_1);  add = idx_1 = src_1 = None
    return index_put
    