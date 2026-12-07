


def forward(self, x_1, idx_1, src_1):
    index_put = torch.ops.aten.index_put.default(x_1, [idx_1], src_1);  idx_1 = src_1 = None
    sin = torch.ops.aten.sin.default(index_put)
    copy_ = torch.ops.aten.copy_.default(x_1, index_put);  x_1 = index_put = copy_ = None
    return sin
    