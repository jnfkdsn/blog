class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[3, 4]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:39 in view_only, code: return x.t()
        permute: "f32[4, 3]" = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        return (permute,)
