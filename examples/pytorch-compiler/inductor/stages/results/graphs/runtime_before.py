


def forward(self, x_1):
    mul = torch.ops.aten.mul.Tensor(x_1, 3)
    add = torch.ops.aten.add.Tensor(x_1, mul);  x_1 = mul = None
    return add
    