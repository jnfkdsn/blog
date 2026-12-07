


def forward(self, x_1):
    clone = torch.ops.aten.clone.default(x_1);  x_1 = None
    sin = torch.ops.aten.sin.default(clone);  clone = None
    return sin
    