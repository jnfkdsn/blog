class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[3, 4]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/gpu.py:43 in flatten_transpose, code: return x.t().reshape(-1)
        permute: "f32[4, 3]" = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        clone: "f32[4, 3]" = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        view: "f32[12]" = torch.ops.aten.reshape.default(clone, [12]);  clone = None
        return (view,)
