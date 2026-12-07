


def forward(self, arg0_1, arg1_1, arg2_1):
    mm = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg1_1 = None
    mm_1 = torch.ops.aten.mm.default(arg0_1, arg2_1);  arg0_1 = arg2_1 = None
    sum_1 = torch.ops.aten.sum.default(mm);  mm = None
    sum_2 = torch.ops.aten.sum.default(mm_1);  mm_1 = None
    return (sum_1, sum_2)
    