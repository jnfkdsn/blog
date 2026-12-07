


def forward(self, x_1, idx_1, src_1):
    index_put = torch.ops.aten.index_put.default(x_1, [idx_1], src_1);  x_1 = idx_1 = src_1 = None
    return index_put
    