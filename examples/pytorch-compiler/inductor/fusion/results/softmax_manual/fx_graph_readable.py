class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16384, 1024]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:53 in softmax_manual, code: m = x.amax(-1, keepdim=True)
        amax: "f32[16384, 1]" = torch.ops.aten.amax.default(arg0_1, [-1], True)

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:54 in softmax_manual, code: e = torch.exp(x - m)
        sub: "f32[16384, 1024]" = torch.ops.aten.sub.Tensor(arg0_1, amax);  arg0_1 = amax = None
        exp: "f32[16384, 1024]" = torch.ops.aten.exp.default(sub);  sub = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:55 in softmax_manual, code: return e / e.sum(-1, keepdim=True)
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[16384, 1024]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        return (div,)
