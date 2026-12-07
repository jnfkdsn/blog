class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[262144, 12]"):
        # File: <eval_with_key>.111:5 in forward, code: add = x + 1;  x = None
        add: "f32[262144, 12]" = torch.ops.aten.add.Tensor(arg0_1, 1);  arg0_1 = None
        return (add,)
