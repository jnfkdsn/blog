class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16777216]", arg1_1: "f32[16777216]", arg2_1: "f32[16777216]", arg3_1: "f32[16777216]", arg4_1: "f32[16777216]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:47 in reuse5, code: a = x1 + x2 + x3 + x4 + x5       # 5 buffer reads > realize_reads_threshold (4)
        add: "f32[16777216]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        add_1: "f32[16777216]" = torch.ops.aten.add.Tensor(add, arg2_1);  add = arg2_1 = None
        add_2: "f32[16777216]" = torch.ops.aten.add.Tensor(add_1, arg3_1);  add_1 = arg3_1 = None
        add_3: "f32[16777216]" = torch.ops.aten.add.Tensor(add_2, arg4_1);  add_2 = arg4_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:48 in reuse5, code: return a.sin(), a.view(ROWS, -1).sum(1)
        sin: "f32[16777216]" = torch.ops.aten.sin.default(add_3)
        view: "f32[16384, 1024]" = torch.ops.aten.reshape.default(add_3, [16384, -1]);  add_3 = None
        sum_1: "f32[16384]" = torch.ops.aten.sum.dim_IntList(view, [1]);  view = None
        return (sin, sum_1)
