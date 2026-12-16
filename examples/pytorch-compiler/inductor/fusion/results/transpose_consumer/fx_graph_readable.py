class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4096, 4096]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:78 in transpose_consumer, code: a = x.exp()
        exp: "f32[4096, 4096]" = torch.ops.aten.exp.default(arg0_1);  arg0_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:79 in transpose_consumer, code: return a, a.t().contiguous() + 1.0
        permute: "f32[4096, 4096]" = torch.ops.aten.permute.default(exp, [1, 0])
        clone: "f32[4096, 4096]" = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        add: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(clone, 1.0);  clone = None
        return (exp, add)
