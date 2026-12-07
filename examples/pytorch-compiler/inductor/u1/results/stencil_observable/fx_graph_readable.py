class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16777216]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:84 in stencil_observable, code: a = x.exp()
        exp: "f32[16777216]" = torch.ops.aten.exp.default(arg0_1);  arg0_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:85 in stencil_observable, code: return a, a[:-1] + a[1:]
        slice_1: "f32[16777215]" = torch.ops.aten.slice.Tensor(exp, 0, 0, -1)
        slice_2: "f32[16777215]" = torch.ops.aten.slice.Tensor(exp, 0, 1, 9223372036854775807)
        add: "f32[16777215]" = torch.ops.aten.add.Tensor(slice_1, slice_2);  slice_1 = slice_2 = None
        return (exp, add)
