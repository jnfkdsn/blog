class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4096, 4096]", arg1_1: "f32[4096, 4096]", arg2_1: "f32[4096]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:103 in linear_relu, code: return torch.relu(x @ w + b)
        mm: "f32[4096, 4096]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        add: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(mm, arg2_1);  mm = arg2_1 = None
        relu: "f32[4096, 4096]" = torch.ops.aten.relu.default(add);  add = None
        return (relu,)
