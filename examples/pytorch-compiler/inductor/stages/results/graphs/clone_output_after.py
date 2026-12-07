


def forward(self, x_1):
    clone = torch.ops.aten.clone.default(x_1)
    return (clone, x_1)
    