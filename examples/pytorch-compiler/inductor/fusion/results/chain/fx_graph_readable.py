class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16777216]", arg1_1: "f32[16777216]", arg2_1: "f32[16777216]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:31 in chain, code: return torch.relu(x + y) * z
        add: "f32[16777216]" = torch.ops.aten.add.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        relu: "f32[16777216]" = torch.ops.aten.relu.default(add);  add = None
        mul: "f32[16777216]" = torch.ops.aten.mul.Tensor(relu, arg2_1);  relu = arg2_1 = None
        return (mul,)
