


def forward(self, x_1):
    sin = torch.ops.aten.sin.default(x_1);  x_1 = None
    return sin
    