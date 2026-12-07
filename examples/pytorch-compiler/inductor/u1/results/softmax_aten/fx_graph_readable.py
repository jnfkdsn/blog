class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16384, 1024]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:59 in softmax_aten, code: return torch.softmax(x, -1)
        amax: "f32[16384, 1]" = torch.ops.aten.amax.default(arg0_1, [-1], True)
        sub: "f32[16384, 1024]" = torch.ops.aten.sub.Tensor(arg0_1, amax);  arg0_1 = amax = None
        exp: "f32[16384, 1024]" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[16384, 1024]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        return (div,)
