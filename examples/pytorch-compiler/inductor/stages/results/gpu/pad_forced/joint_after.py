


def forward(self, arg0_1, arg1_1):
    constant_pad_nd_default = torch.ops.aten.constant_pad_nd.default(arg0_1, [0, 1, 0, 0]);  arg0_1 = None
    constant_pad_nd_default_1 = torch.ops.aten.constant_pad_nd.default(arg1_1, [0, 0, 0, 1]);  arg1_1 = None
    mm_default = torch.ops.aten.mm.default(constant_pad_nd_default, constant_pad_nd_default_1);  constant_pad_nd_default = constant_pad_nd_default_1 = None
    return (mm_default,)
    