class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[2, 4, 32, 64]", arg1_1: "f16[2, 4, 32, 64]", arg2_1: "f16[2, 4, 32, 64]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:27 in attention_sigmoid, code: return ((q @ k.transpose(-2, -1)) * 0.125).sigmoid() @ v
        expand: "f16[2, 4, 32, 64]" = torch.ops.aten.expand.default(arg1_1, [2, 4, 32, 64]);  arg1_1 = None
        view: "f16[8, 32, 64]" = torch.ops.aten.reshape.default(expand, [8, 32, 64]);  expand = None
        permute: "f16[2, 4, 64, 32]" = torch.ops.aten.permute.default(arg0_1, [0, 1, 3, 2]);  arg0_1 = None
        expand_1: "f16[2, 4, 64, 32]" = torch.ops.aten.expand.default(permute, [2, 4, 64, 32]);  permute = None
        view_1: "f16[8, 64, 32]" = torch.ops.aten.reshape.default(expand_1, [8, 64, 32]);  expand_1 = None
        bmm: "f16[8, 32, 32]" = torch.ops.aten.bmm.default(view, view_1);  view = view_1 = None
        view_2: "f16[2, 4, 32, 32]" = torch.ops.aten.reshape.default(bmm, [2, 4, 32, 32]);  bmm = None
        mul: "f16[2, 4, 32, 32]" = torch.ops.aten.mul.Tensor(view_2, 0.125);  view_2 = None
        sigmoid: "f16[2, 4, 32, 32]" = torch.ops.aten.sigmoid.default(mul);  mul = None
        expand_2: "f16[2, 4, 32, 32]" = torch.ops.aten.expand.default(sigmoid, [2, 4, 32, 32]);  sigmoid = None
        view_3: "f16[8, 32, 32]" = torch.ops.aten.reshape.default(expand_2, [8, 32, 32]);  expand_2 = None
        expand_3: "f16[2, 4, 32, 64]" = torch.ops.aten.expand.default(arg2_1, [2, 4, 32, 64]);  arg2_1 = None
        view_4: "f16[8, 32, 64]" = torch.ops.aten.reshape.default(expand_3, [8, 32, 64]);  expand_3 = None
        bmm_1: "f16[8, 32, 64]" = torch.ops.aten.bmm.default(view_3, view_4);  view_3 = view_4 = None
        view_5: "f16[2, 4, 32, 64]" = torch.ops.aten.reshape.default(bmm_1, [2, 4, 32, 64]);  bmm_1 = None
        return (view_5,)
