


def forward(self, x_1):
    relu_default = torch.ops.aten.relu.default(x_1);  x_1 = None
    mul = torch.ops.aten.mul.Tensor(relu_default, 2);  relu_default = None
    return mul
    