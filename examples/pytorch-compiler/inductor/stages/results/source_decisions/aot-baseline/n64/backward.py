


def forward(self, primals_1, tangents_1):
    expand = torch.ops.aten.expand.default(tangents_1, [64]);  tangents_1 = None
    sigmoid = torch.ops.aten.sigmoid.default(primals_1);  primals_1 = None
    alias = torch.ops.aten.alias.default(sigmoid);  sigmoid = None
    alias_1 = torch.ops.aten.alias.default(alias);  alias = None
    sub = torch.ops.aten.sub.Tensor(1, alias_1)
    mul = torch.ops.aten.mul.Tensor(alias_1, sub);  alias_1 = sub = None
    mul_1 = torch.ops.aten.mul.Tensor(expand, mul);  expand = mul = None
    return (mul_1,)
    