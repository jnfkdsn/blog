


def forward(self, alias, tangents_1):
    expand = torch.ops.aten.expand.default(tangents_1, [4]);  tangents_1 = None
    alias_1 = torch.ops.aten.alias.default(alias);  alias = None
    sub = torch.ops.aten.sub.Tensor(1, alias_1)
    mul = torch.ops.aten.mul.Tensor(alias_1, sub);  alias_1 = sub = None
    mul_1 = torch.ops.aten.mul.Tensor(expand, mul);  expand = mul = None
    return (mul_1,)
    