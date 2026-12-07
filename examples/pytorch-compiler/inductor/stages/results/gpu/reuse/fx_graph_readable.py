class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[256, 256]", arg1_1: "f16[256, 256]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:47 in chain, code: a = x @ w
        mm: "f16[256, 256]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:48 in chain, code: b = a @ w
        mm_1: "f16[256, 256]" = torch.ops.aten.mm.default(mm, arg1_1);  mm = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:49 in chain, code: return b @ w
        mm_2: "f16[256, 256]" = torch.ops.aten.mm.default(mm_1, arg1_1);  mm_1 = arg1_1 = None
        return (mm_2,)
