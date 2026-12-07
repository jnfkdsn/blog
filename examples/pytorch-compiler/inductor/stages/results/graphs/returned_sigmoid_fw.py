


def forward(self, primals_1):
    sigmoid = torch.ops.aten.sigmoid.default(primals_1);  primals_1 = None
    sum_1 = torch.ops.aten.sum.default(sigmoid)
    return (sum_1, sigmoid, sigmoid)
    