class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[256, 255]", arg1_1: "f16[255, 256]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:31 in matmul, code: return a @ b
        constant_pad_nd_default: "f16[256, 256]" = torch.ops.aten.constant_pad_nd.default(arg0_1, [0, 1, 0, 0]);  arg0_1 = None
        constant_pad_nd_default_1: "f16[256, 256]" = torch.ops.aten.constant_pad_nd.default(arg1_1, [0, 0, 0, 1]);  arg1_1 = None
        mm_default: "f16[256, 256]" = torch.ops.aten.mm.default(constant_pad_nd_default, constant_pad_nd_default_1);  constant_pad_nd_default = constant_pad_nd_default_1 = None
        return (mm_default,)
