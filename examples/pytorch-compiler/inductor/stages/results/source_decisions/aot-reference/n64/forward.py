


def forward(self, primals_1):
    sigmoid = torch.ops.aten.sigmoid.default(primals_1);  primals_1 = None
    alias = torch.ops.aten.alias.default(sigmoid)
    sum_1 = torch.ops.aten.sum.default(sigmoid);  sigmoid = None
    alias_1 = torch.ops.aten.alias.default(alias);  alias = None
    sub = torch.ops.aten.sub.Tensor(1, alias_1)
    mul = torch.ops.aten.mul.Tensor(alias_1, sub);  alias_1 = sub = None
    return (sum_1, mul)
    