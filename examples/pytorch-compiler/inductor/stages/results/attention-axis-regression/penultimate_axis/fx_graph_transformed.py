class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f16[2, 4, 32, 64]", arg1_1: "f16[2, 4, 32, 64]", arg2_1: "f16[2, 4, 32, 64]"):
        # No stacktrace found for following nodes
        _scaled_dot_product_flash_attention_default = torch.ops.aten._scaled_dot_product_flash_attention.default(arg1_1, arg0_1, arg2_1, scale = 0.125);  arg1_1 = arg0_1 = arg2_1 = None

        # File: /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/stages/attention_axes.py:34 in attention, code: return ((q @ k.transpose(-2, -1)) * 0.125).softmax(dim) @ v
        getitem: "f16[2, 4, 32, 64]" = _scaled_dot_product_flash_attention_default[0];  _scaled_dot_product_flash_attention_default = None
        return (getitem,)
