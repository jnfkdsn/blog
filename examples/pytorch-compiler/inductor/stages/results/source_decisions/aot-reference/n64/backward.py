


def forward(self, mul, tangents_1):
    expand = torch.ops.aten.expand.default(tangents_1, [64]);  tangents_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(expand, mul);  expand = mul = None
    return (mul_1,)
    