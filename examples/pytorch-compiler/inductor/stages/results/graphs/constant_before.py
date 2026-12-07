


def forward(self, x_1):
    full = torch.ops.aten.full.default([4], 2.0, device = device(type='cpu'), pin_memory = False)
    mul = torch.ops.aten.mul.Tensor(full, 3);  full = None
    add = torch.ops.aten.add.Tensor(x_1, mul);  x_1 = mul = None
    return add
    