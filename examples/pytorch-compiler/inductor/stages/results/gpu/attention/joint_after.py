


def forward(self, arg0_1, arg1_1, arg2_1):
    _scaled_dot_product_flash_attention_default = torch.ops.aten._scaled_dot_product_flash_attention.default(arg1_1, arg0_1, arg2_1, scale = 0.125);  arg1_1 = arg0_1 = arg2_1 = None
    getitem = _scaled_dot_product_flash_attention_default[0];  _scaled_dot_product_flash_attention_default = None
    return (getitem,)
    