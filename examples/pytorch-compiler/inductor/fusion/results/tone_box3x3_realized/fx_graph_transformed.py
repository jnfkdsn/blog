class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4096, 4096]"):
        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:93 in tone_then_box3x3, code: a = torch.tanh(a * 1.1 + 0.05)
        mul: "f32[4096, 4096]" = torch.ops.aten.mul.Tensor(arg0_1, 1.1);  arg0_1 = None
        add: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(mul, 0.05);  mul = None
        tanh: "f32[4096, 4096]" = torch.ops.aten.tanh.default(add);  add = None
        mul_1: "f32[4096, 4096]" = torch.ops.aten.mul.Tensor(tanh, 1.1);  tanh = None
        add_1: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(mul_1, 0.05);  mul_1 = None
        tanh_1: "f32[4096, 4096]" = torch.ops.aten.tanh.default(add_1);  add_1 = None
        mul_2: "f32[4096, 4096]" = torch.ops.aten.mul.Tensor(tanh_1, 1.1);  tanh_1 = None
        add_2: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(mul_2, 0.05);  mul_2 = None
        tanh_2: "f32[4096, 4096]" = torch.ops.aten.tanh.default(add_2);  add_2 = None
        mul_3: "f32[4096, 4096]" = torch.ops.aten.mul.Tensor(tanh_2, 1.1);  tanh_2 = None
        add_3: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(mul_3, 0.05);  mul_3 = None
        tanh_3: "f32[4096, 4096]" = torch.ops.aten.tanh.default(add_3);  add_3 = None
        mul_4: "f32[4096, 4096]" = torch.ops.aten.mul.Tensor(tanh_3, 1.1);  tanh_3 = None
        add_4: "f32[4096, 4096]" = torch.ops.aten.add.Tensor(mul_4, 0.05);  mul_4 = None
        tanh_4: "f32[4096, 4096]" = torch.ops.aten.tanh.default(add_4);  add_4 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:95 in tone_then_box3x3, code: a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        slice_1: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 0, -2)
        slice_2: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_1, 1, 0, -2);  slice_1 = None
        slice_3: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 0, -2)
        slice_4: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_3, 1, 1, -1);  slice_3 = None
        add_5: "f32[4094, 4094]" = torch.ops.aten.add.Tensor(slice_2, slice_4);  slice_2 = slice_4 = None
        slice_5: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 0, -2)
        slice_6: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_5, 1, 2, 9223372036854775807);  slice_5 = None
        add_6: "f32[4094, 4094]" = torch.ops.aten.add.Tensor(add_5, slice_6);  add_5 = slice_6 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:96 in tone_then_box3x3, code: + a[1:-1, :-2] + a[1:-1, 1:-1] + a[1:-1, 2:]
        slice_7: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 1, -1)
        slice_8: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_7, 1, 0, -2);  slice_7 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:95 in tone_then_box3x3, code: a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        add_7: "f32[4094, 4094]" = torch.ops.aten.add.Tensor(add_6, slice_8);  add_6 = slice_8 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:96 in tone_then_box3x3, code: + a[1:-1, :-2] + a[1:-1, 1:-1] + a[1:-1, 2:]
        slice_9: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 1, -1)
        slice_10: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_9, 1, 1, -1);  slice_9 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:95 in tone_then_box3x3, code: a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        add_8: "f32[4094, 4094]" = torch.ops.aten.add.Tensor(add_7, slice_10);  add_7 = slice_10 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:96 in tone_then_box3x3, code: + a[1:-1, :-2] + a[1:-1, 1:-1] + a[1:-1, 2:]
        slice_11: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 1, -1)
        slice_12: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_11, 1, 2, 9223372036854775807);  slice_11 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:95 in tone_then_box3x3, code: a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        add_9: "f32[4094, 4094]" = torch.ops.aten.add.Tensor(add_8, slice_12);  add_8 = slice_12 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:97 in tone_then_box3x3, code: + a[2:, :-2] + a[2:, 1:-1] + a[2:, 2:]
        slice_13: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 2, 9223372036854775807)
        slice_14: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_13, 1, 0, -2);  slice_13 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:95 in tone_then_box3x3, code: a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        add_10: "f32[4094, 4094]" = torch.ops.aten.add.Tensor(add_9, slice_14);  add_9 = slice_14 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:97 in tone_then_box3x3, code: + a[2:, :-2] + a[2:, 1:-1] + a[2:, 2:]
        slice_15: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 2, 9223372036854775807)
        slice_16: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_15, 1, 1, -1);  slice_15 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:95 in tone_then_box3x3, code: a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        add_11: "f32[4094, 4094]" = torch.ops.aten.add.Tensor(add_10, slice_16);  add_10 = slice_16 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:97 in tone_then_box3x3, code: + a[2:, :-2] + a[2:, 1:-1] + a[2:, 2:]
        slice_17: "f32[4094, 4096]" = torch.ops.aten.slice.Tensor(tanh_4, 0, 2, 9223372036854775807);  tanh_4 = None
        slice_18: "f32[4094, 4094]" = torch.ops.aten.slice.Tensor(slice_17, 1, 2, 9223372036854775807);  slice_17 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:95 in tone_then_box3x3, code: a[:-2, :-2] + a[:-2, 1:-1] + a[:-2, 2:]
        add_12: "f32[4094, 4094]" = torch.ops.aten.add.Tensor(add_11, slice_18);  add_11 = slice_18 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/aicompiler-labs/pytorch-compiler/inductor-opt/u1_fusion/cases.py:94 in tone_then_box3x3, code: return (
        mul_5: "f32[4094, 4094]" = torch.ops.aten.mul.Tensor(add_12, 0.1111111111111111);  add_12 = None
        return (mul_5,)
