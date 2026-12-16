class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16777216]", arg1_1: "f32[16777216]", arg2_1: "f32[16777216]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:42 in reuse3, code: a = x1 + x2 + x3                 # 3 buffer reads <= realize_reads_threshold (4)
        add: "f32[16777216]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        add_1: "f32[16777216]" = torch.ops.aten.add.Tensor(add, arg2_1);  add = arg2_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:43 in reuse3, code: return a.sin(), a.view(ROWS, -1).sum(1)
        sin: "f32[16777216]" = torch.ops.aten.sin.default(add_1)
        view: "f32[16384, 1024]" = torch.ops.aten.reshape.default(add_1, [16384, -1]);  add_1 = None
        sum_1: "f32[16384]" = torch.ops.aten.sum.dim_IntList(view, [1]);  view = None
        return (sin, sum_1)
