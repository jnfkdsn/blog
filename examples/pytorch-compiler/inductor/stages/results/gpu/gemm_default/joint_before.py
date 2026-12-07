


def forward(self, arg0_1, arg1_1, arg2_1):
    mm = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
    add = torch.ops.aten.add.Tensor(mm, arg2_1);  mm = arg2_1 = None
    relu = torch.ops.aten.relu.default(add);  add = None
    return (relu,)
    