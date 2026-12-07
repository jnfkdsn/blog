class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[8, 8, 3, 3]", arg1_1: "f32[8]", arg2_1: "f32[4, 8, 64, 64]", arg3_1: "f32[8]", arg4_1: "f32[8]", arg5_1: "f32[8]", arg6_1: "f32[8]"):
        # File: <eval_with_key>.76 from /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/pre_grad/models.py:40 in forward:5 in forward, code: conv = self.conv(x);  x = None
        convolution: "f32[4, 8, 64, 64]" = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None

        # File: <eval_with_key>.76 from /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/pre_grad/models.py:40 in forward:6 in forward, code: bn = self.bn(conv);  conv = None
        add: "f32[8]" = torch.ops.aten.add.Tensor(arg4_1, 1e-05);  arg4_1 = None
        rsqrt: "f32[8]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg3_1, -1);  arg3_1 = None
        unsqueeze_1: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        unsqueeze_2: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        sub: "f32[4, 8, 64, 64]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        mul: "f32[4, 8, 64, 64]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_5: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[4, 8, 64, 64]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg6_1, -1);  arg6_1 = None
        unsqueeze_7: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[4, 8, 64, 64]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None
        return (add_1,)
