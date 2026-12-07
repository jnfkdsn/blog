class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[8]", arg1_1: "f32[8]", arg2_1: "f32[8, 8, 3, 3]", arg3_1: "f32[8]", arg4_1: "f32[8]", arg5_1: "f32[8]", arg6_1: "f32[4, 8, 64, 64]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/venvs/inductor-gpu/lib/python3.12/site-packages/torch/_inductor/fx_passes/efficient_conv_bn_eval.py:72 in efficient_conv_bn_eval, code: coefff_on_the_fly = bn_weight.view_as(weight_coeff) * weight_coeff
        view_1: "f32[8, 1, 1, 1]" = torch.ops.aten.reshape.default(arg4_1, [8, 1, 1, 1]);  arg4_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/venvs/inductor-gpu/lib/python3.12/site-packages/torch/_inductor/fx_passes/efficient_conv_bn_eval.py:70 in efficient_conv_bn_eval, code: weight_coeff = torch.rsqrt(bn.running_var + bn.eps).reshape(target_shape)
        add: "f32[8]" = torch.ops.aten.add.Tensor(arg0_1, 1e-05);  arg0_1 = None
        rsqrt: "f32[8]" = torch.ops.aten.rsqrt.default(add);  add = None
        view: "f32[8, 1, 1, 1]" = torch.ops.aten.reshape.default(rsqrt, [-1, 1, 1, 1]);  rsqrt = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/venvs/inductor-gpu/lib/python3.12/site-packages/torch/_inductor/fx_passes/efficient_conv_bn_eval.py:72 in efficient_conv_bn_eval, code: coefff_on_the_fly = bn_weight.view_as(weight_coeff) * weight_coeff
        mul: "f32[8, 1, 1, 1]" = torch.ops.aten.mul.Tensor(view_1, view);  view_1 = view = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/venvs/inductor-gpu/lib/python3.12/site-packages/torch/_inductor/fx_passes/efficient_conv_bn_eval.py:75 in efficient_conv_bn_eval, code: weight_on_the_fly = weight_on_the_fly * coefff_on_the_fly
        mul_1: "f32[8, 8, 3, 3]" = torch.ops.aten.mul.Tensor(arg2_1, mul);  arg2_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/venvs/inductor-gpu/lib/python3.12/site-packages/torch/_inductor/fx_passes/efficient_conv_bn_eval.py:77 in efficient_conv_bn_eval, code: bias_on_the_fly = bn_bias + coefff_on_the_fly.flatten() * (
        view_2: "f32[8]" = torch.ops.aten.reshape.default(mul, [8]);  mul = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/venvs/inductor-gpu/lib/python3.12/site-packages/torch/_inductor/fx_passes/efficient_conv_bn_eval.py:78 in efficient_conv_bn_eval, code: bias_on_the_fly - bn.running_mean
        sub: "f32[8]" = torch.ops.aten.sub.Tensor(arg3_1, arg1_1);  arg3_1 = arg1_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/venvs/inductor-gpu/lib/python3.12/site-packages/torch/_inductor/fx_passes/efficient_conv_bn_eval.py:77 in efficient_conv_bn_eval, code: bias_on_the_fly = bn_bias + coefff_on_the_fly.flatten() * (
        mul_2: "f32[8]" = torch.ops.aten.mul.Tensor(view_2, sub);  view_2 = sub = None
        add_1: "f32[8]" = torch.ops.aten.add.Tensor(arg5_1, mul_2);  arg5_1 = mul_2 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/artifacts/venvs/inductor-gpu/lib/python3.12/site-packages/torch/nn/utils/stateless.py:279 in _functional_call, code: return module(*args, **kwargs)
        convolution: "f32[4, 8, 64, 64]" = torch.ops.aten.convolution.default(arg6_1, mul_1, add_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  arg6_1 = mul_1 = add_1 = None
        return (convolution,)
