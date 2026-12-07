class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[256, 255]", arg1_1: "f16[255, 256]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:31 in matmul, code: return a @ b
        mm: "f16[256, 256]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        return (mm,)
