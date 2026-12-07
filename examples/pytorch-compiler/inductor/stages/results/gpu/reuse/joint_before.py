


def forward(self, arg0_1, arg1_1):
    mm = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = None
    mm_1 = torch.ops.aten.mm.default(mm, arg1_1);  mm = None
    mm_2 = torch.ops.aten.mm.default(mm_1, arg1_1);  mm_1 = arg1_1 = None
    return (mm_2,)
    