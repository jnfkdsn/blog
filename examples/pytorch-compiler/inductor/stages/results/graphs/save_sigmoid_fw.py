


def forward(self, primals_1):
    sigmoid = torch.ops.aten.sigmoid.default(primals_1);  primals_1 = None
    alias = torch.ops.aten.alias.default(sigmoid)
    sum_1 = torch.ops.aten.sum.default(sigmoid);  sigmoid = None
    return (sum_1, alias)
    