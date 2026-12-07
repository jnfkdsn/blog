class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[256, 256]", arg1_1: "f32[256, 256]", arg2_1: "f32[256, 256]", arg3_1: "f32[256, 256]", arg4_1: "f32[256, 256]", arg5_1: "f32[256, 256]"):
        # File: <eval_with_key>.33:13 in forward, code: stack = torch.stack([getitem, getitem_1, getitem_2], dim = 0);  getitem = getitem_1 = getitem_2 = None
        cat_1: "f32[768, 256]" = torch.ops.aten.cat.default([arg3_1, arg4_1, arg5_1]);  arg3_1 = arg4_1 = arg5_1 = None
        view_1: "f32[3, 256, 256]" = torch.ops.aten.reshape.default(cat_1, [3, 256, 256]);  cat_1 = None

        # File: <eval_with_key>.33:10 in forward, code: stack_1 = torch.stack([weights_0, weights_1, weights_2], dim = 0);  weights_0 = weights_1 = weights_2 = None
        cat: "f32[768, 256]" = torch.ops.aten.cat.default([arg0_1, arg1_1, arg2_1]);  arg0_1 = arg1_1 = arg2_1 = None
        view: "f32[3, 256, 256]" = torch.ops.aten.reshape.default(cat, [3, 256, 256]);  cat = None

        # File: <eval_with_key>.33:11 in forward, code: transpose = torch.transpose(stack_1, 1, 2);  stack_1 = None
        permute: "f32[3, 256, 256]" = torch.ops.aten.permute.default(view, [0, 2, 1]);  view = None

        # File: <eval_with_key>.33:14 in forward, code: bmm = torch.bmm(stack, transpose);  stack = transpose = None
        bmm: "f32[3, 256, 256]" = torch.ops.aten.bmm.default(view_1, permute);  view_1 = permute = None

        # File: <eval_with_key>.33:15 in forward, code: unbind = torch.unbind(bmm, dim = 0);  bmm = None
        unbind = torch.ops.aten.unbind.int(bmm);  bmm = None
        getitem: "f32[256, 256]" = unbind[0]
        getitem_1: "f32[256, 256]" = unbind[1]
        getitem_2: "f32[256, 256]" = unbind[2];  unbind = None
        return (getitem, getitem_1, getitem_2)
