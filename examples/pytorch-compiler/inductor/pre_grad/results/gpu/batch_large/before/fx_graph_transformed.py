class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[256, 256]", arg1_1: "f32[256, 256]", arg2_1: "f32[256, 256]", arg3_1: "f32[256, 256]", arg4_1: "f32[256, 256]", arg5_1: "f32[256, 256]"):
        # File: <eval_with_key>.30 from /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/pre_grad/models.py:54 in forward:7 in forward, code: linear = torch._C._nn.linear(getitem, weights_0);  getitem = weights_0 = None
        permute: "f32[256, 256]" = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        mm: "f32[256, 256]" = torch.ops.aten.mm.default(arg1_1, permute);  arg1_1 = permute = None

        # File: <eval_with_key>.30 from /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/pre_grad/models.py:54 in forward:10 in forward, code: linear_1 = torch._C._nn.linear(getitem_1, weights_1);  getitem_1 = weights_1 = None
        permute_1: "f32[256, 256]" = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
        mm_1: "f32[256, 256]" = torch.ops.aten.mm.default(arg3_1, permute_1);  arg3_1 = permute_1 = None

        # File: <eval_with_key>.30 from /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/pre_grad/models.py:54 in forward:13 in forward, code: linear_2 = torch._C._nn.linear(getitem_2, weights_2);  getitem_2 = weights_2 = None
        permute_2: "f32[256, 256]" = torch.ops.aten.permute.default(arg4_1, [1, 0]);  arg4_1 = None
        mm_2: "f32[256, 256]" = torch.ops.aten.mm.default(arg5_1, permute_2);  arg5_1 = permute_2 = None
        return (mm, mm_1, mm_2)
