


def forward(self, sigmoid, tangents_1, tangents_2):
    expand = torch.ops.aten.expand.default(tangents_1, [4]);  tangents_1 = None
    add = torch.ops.aten.add.Tensor(tangents_2, expand);  tangents_2 = expand = None
    alias = torch.ops.aten.alias.default(sigmoid);  sigmoid = None
    alias_1 = torch.ops.aten.alias.default(alias);  alias = None
    sub = torch.ops.aten.sub.Tensor(1, alias_1)
    mul = torch.ops.aten.mul.Tensor(alias_1, sub);  alias_1 = sub = None
    mul_1 = torch.ops.aten.mul.Tensor(add, mul);  add = mul = None
    return (mul_1,)
    