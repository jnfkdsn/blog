


def forward(self, x_1, idx_1, src_1):
    index_put = torch.ops.aten.index_put_.default(x_1, [idx_1], src_1);  x_1 = idx_1 = src_1 = None
    sin = torch.ops.aten.sin.default(index_put);  index_put = None
    return sin
    