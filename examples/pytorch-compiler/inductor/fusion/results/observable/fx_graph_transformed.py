class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16777216]", arg1_1: "f32[16777216]", arg2_1: "f32[16777216]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:36 in observable, code: a = torch.relu(x + y)
        add: "f32[16777216]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        relu: "f32[16777216]" = torch.ops.aten.relu.default(add);  add = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:37 in observable, code: return a, a * z
        mul: "f32[16777216]" = torch.ops.aten.mul.Tensor(relu, arg2_1);  arg2_1 = None
        return (relu, mul)
