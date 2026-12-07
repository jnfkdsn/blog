


def forward(self, x_1):
    full_default = torch.ops.aten.full.default([4], 6.0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
    add = torch.ops.aten.add.Tensor(x_1, full_default);  x_1 = full_default = None
    return add
    