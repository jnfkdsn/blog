class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16384, 1024]", arg1_1: "f32[1024]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:63 in rmsnorm_manual, code: r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        pow_1: "f32[16384, 1024]" = torch.ops.aten.pow.Tensor_Scalar(arg0_1, 2)
        mean: "f32[16384, 1]" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add: "f32[16384, 1]" = torch.ops.aten.add.Tensor(mean, 1e-06);  mean = None
        rsqrt: "f32[16384, 1]" = torch.ops.aten.rsqrt.default(add);  add = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:64 in rmsnorm_manual, code: return x * r * w
        mul: "f32[16384, 1024]" = torch.ops.aten.mul.Tensor(arg0_1, rsqrt);  arg0_1 = rsqrt = None
        mul_1: "f32[16384, 1024]" = torch.ops.aten.mul.Tensor(mul, arg1_1);  mul = arg1_1 = None
        return (mul_1,)
