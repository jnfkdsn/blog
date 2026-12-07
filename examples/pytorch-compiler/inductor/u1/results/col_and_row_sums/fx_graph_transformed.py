class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16384, 1024]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:73 in col_and_row_sums, code: return x.sum(0), x.sum(1)
        sum_1: "f32[1024]" = torch.ops.aten.sum.dim_IntList(arg0_1, [0])
        sum_2: "f32[16384]" = torch.ops.aten.sum.dim_IntList(arg0_1, [1]);  arg0_1 = None
        return (sum_1, sum_2)
