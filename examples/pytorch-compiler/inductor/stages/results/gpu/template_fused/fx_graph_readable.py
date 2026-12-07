class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[256, 256]", arg1_1: "f16[256, 256]", arg2_1: "f16[256]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:35 in gemm, code: return ((a @ b) + bias).relu()
        mm: "f16[256, 256]" = torch.ops.aten.mm.default(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        add: "f16[256, 256]" = torch.ops.aten.add.Tensor(mm, arg2_1);  mm = arg2_1 = None
        relu: "f16[256, 256]" = torch.ops.aten.relu.default(add);  add = None
        return (relu,)
