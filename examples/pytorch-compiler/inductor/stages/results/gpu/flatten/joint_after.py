


def forward(self, arg0_1):
    permute = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
    clone = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
    view = torch.ops.aten.view.default(clone, [12]);  clone = None
    return (view,)
    