class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[256, 256]", arg1_1: "f16[256, 256]", arg2_1: "f16[256, 256]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:59 in branch_sums, code: a = x @ w1
        mm: "f16[256, 256]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg1_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:60 in branch_sums, code: b = x @ w2
        mm_1: "f16[256, 256]" = torch.ops.aten.mm.default(arg0_1, arg2_1);  arg0_1 = arg2_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:61 in branch_sums, code: return a.sum(), b.sum()
        sum_1: "f16[]" = torch.ops.aten.sum.default(mm);  mm = None
        sum_2: "f16[]" = torch.ops.aten.sum.default(mm_1);  mm_1 = None
        return (sum_1, sum_2)
