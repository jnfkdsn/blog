


def forward(self, x_1):
    relu = torch.ops.aten.relu.default(x_1);  x_1 = None
    relu_1 = torch.ops.aten.relu.default(relu);  relu = None
    mul = torch.ops.aten.mul.Tensor(relu_1, 2);  relu_1 = None
    return mul
    