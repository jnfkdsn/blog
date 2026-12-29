"""The graph, signature, call tree and observation of storage are separate evidence."""
import torch

torch.set_num_threads(1)
x = torch.tensor([[1., -2, 3], [4, 0, -1]])


class Block(torch.nn.Module):
    def __init__(self, form):
        super().__init__()
        self.form = form
        self.weight = torch.nn.Parameter(torch.tensor([[2., 0.], [1., 5.], [1., -2.]]),
                                         requires_grad=False)
        self.register_buffer("bias", torch.tensor([1., 2.]))

    def forward(self, x):
        c = torch.mm(x, self.weight)
        y = torch.relu(torch.add(c, self.bias, alpha=2 if self.form == "twice" else 1))
        if self.form == "dict":
            return {"pre": c, "post": y}
        if self.form == "single":
            return y
        if self.form == "one":
            return (y,)
        if self.form == "reverse":
            return y, c
        if self.form == "repeat":
            return y, y
        if self.form == "clone":
            return y, y.clone()
        if self.form == "view":
            return y, y[:, :]
        if self.form == "write":
            self.bias.add_(1)
        return c, y


def describe(ep):
    print([str(n.target) for n in ep.graph.nodes if n.op == "call_function"])
    print([(s.kind.name, s.arg.name, s.target) for s in ep.graph_signature.output_specs])


def trial():
    print(torch.__version__)
    programs = {}
    for form in ("pair", "dict", "reverse", "single", "one", "twice", "repeat",
                 "view", "clone", "write"):
        ep = torch.export.export(Block(form), (x,), strict=True)
        programs[form] = ep
        print(form, ep.call_spec.out_spec)
        describe(ep)
        if form == "pair":
            print("public input", ep.call_spec.in_spec)
            print([(s.kind.name, s.arg.name, s.target) for s in ep.graph_signature.input_specs])
            print(ep.graph_module.code.strip())
            for node in ep.graph.nodes:
                if node.op != "output":
                    print(node.name, tuple(node.meta["val"].shape), node.meta["val"].dtype,
                          dict(node.kwargs))
            c, y = ep.module()(x)
            assert c.tolist() == [[3, -16], [7, 2]] and y.tolist() == [[4, 0], [8, 4]]
            print(c.tolist(), y.tolist())
        if form == "twice":
            print("kwargs", next(n.kwargs for n in ep.graph.nodes if n.name == "add"))
            print(ep.module()(x)[1].tolist())
        if form in ("repeat", "view", "clone"):
            a, b = ep.module()(x)
            a[0, 0] = -91
            print("same object", a is b, "second[0,0]", b[0, 0].item())
            assert b[0, 0].item() == (4 if form == "clone" else -91)
        if form == "write":
            pure = ep.run_decompositions({})
            print("functionalized")
            describe(pure)
            assert pure.graph_signature.output_specs[0].kind.name == "BUFFER_MUTATION"
            m = pure.module()
            print("two calls Y", m(x)[1].tolist(), m(x)[1].tolist())
    for a, b in [("pair", "dict"), ("single", "one")]:
        assert programs[a].graph_module.code == programs[b].graph_module.code
        assert programs[a].call_spec.out_spec != programs[b].call_spec.out_spec
        print(a, b, "same FX, different tree")
    linear = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU()).requires_grad_(False)
    linear[0].weight.copy_(torch.tensor([[2., 1, 1], [0., 5, -2]]))
    linear[0].bias.copy_(torch.tensor([1., 2.]))
    ep = torch.export.export(linear.eval(), (x,), strict=True)
    for version in [ep, ep.run_decompositions()]:
        print(version.graph_module.code.strip())
        print(version.module()(x).tolist())


if __name__ == "__main__":
    trial()
