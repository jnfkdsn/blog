class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[262144, 12]"):
        # File: <eval_with_key>.100 from /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/pre_grad/models.py:13 in forward:5 in forward, code: split = x.split(4, dim = -1);  x = None
        split = torch.ops.aten.split.Tensor(arg0_1, 4, -1);  arg0_1 = None
        getitem: "f32[262144, 4]" = split[0]
        getitem_1: "f32[262144, 4]" = split[1]
        getitem_2: "f32[262144, 4]" = split[2];  split = None

        # File: <eval_with_key>.100 from /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/pre_grad/models.py:13 in forward:9 in forward, code: cat = torch.cat([getitem, getitem_1, getitem_2], dim = -1);  getitem = getitem_1 = getitem_2 = None
        cat: "f32[262144, 12]" = torch.ops.aten.cat.default([getitem, getitem_1, getitem_2], -1);  getitem = getitem_1 = getitem_2 = None

        # File: <eval_with_key>.100 from /home/jnfkdsn/workspace/aicompiler-workspace/blog/examples/pytorch-compiler/inductor/pre_grad/models.py:13 in forward:10 in forward, code: add = cat + 1;  cat = None
        add: "f32[262144, 12]" = torch.ops.aten.add.Tensor(cat, 1);  cat = None
        return (add,)
