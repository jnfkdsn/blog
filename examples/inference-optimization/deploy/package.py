"""Build and load in separate processes. Only execute trusted local packages."""

import sys
from zipfile import ZipFile
from head import root, torch, fixture, inputs, timed, store, verify

binary = root / "head.pt2"


def require(x, b):
    n = x.shape[0]
    if not (
        x.shape == (n, 2048)
        and b.shape == (n, 1024)
        and 2 <= n <= 8
        and all(
            t.device == torch.device("cuda:0")
            and t.dtype == torch.float32
            and t.stride() == (t.size(1), 1)
            for t in (x, b)
        )
    ):
        raise ValueError("outside package contract")


def build():
    class Project(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.register_buffer("weight", w)

        def forward(self, x, b):
            return x @ self.weight.T + b

    class Commit(torch.nn.Module):
        def forward(self, previous, update):
            previous.add_(update)
            return previous.sum(-1)

    data = fixture()
    model = Project(data["w"].cuda())
    args = inputs(data, 4)
    n = torch.export.Dim("rows", min=2, max=8)
    exported, t_export = timed(
        lambda: torch.export.export(model, args, dynamic_shapes=({0: n}, {0: n}), strict=True)
    )
    torch.export.save(exported, root / "graph.pt2")
    test = torch.export.load(root / "graph.pt2").module()
    guards = []
    for i, j in [(1, 1), (2, 2), (4, 3), (8, 8), (9, 9)]:
        x, b = inputs(data, i)[0], inputs(data, j)[1]

        def check(f):
            try:
                f(x, b)
                return "ok"
            except (ValueError, RuntimeError, AssertionError) as e:
                return str(e).splitlines()[0]

        guards.append([i, j, check(test), check(require)])
    path, build_ms = timed(
        lambda: torch._inductor.aoti_compile_and_package(exported, package_path=str(binary))
    )
    assert binary.exists()
    state = (torch.zeros(2, 3), torch.ones(2, 3))
    ep = torch.export.export(Commit(), state, strict=True).run_decompositions()
    before = state[0].clone()
    pure = ep.graph_module(*state)
    assert torch.equal(state[0], before)
    answer = ep.module()(*state)
    assert torch.equal(state[0], pure[0]) and torch.equal(pure[1], answer)
    with ZipFile(path) as z:
        names = z.namelist()
    store(
        "build",
        dict(
            export_ms=t_export,
            build_ms=build_ms,
            graph_bytes=(root / "graph.pt2").stat().st_size,
            package_bytes=binary.stat().st_size,
            archive=names,
            graph=exported.graph_module.code,
            bounds=str(exported.range_constraints),
            signature=str(exported.graph_signature),
            guards=guards,
            functional=ep.graph_module.code,
            state_signature=str(ep.graph_signature),
            before=before.tolist(),
            after=state[0].tolist(),
            result=answer.tolist(),
        ),
    )


def load():
    data = fixture()
    args = inputs(data, 4)
    f, cost = timed(lambda: torch._inductor.aoti_load_package(str(binary)))

    def call():
        require(*args)
        return f(*args)

    first, first_ms = timed(call)
    result = dict(load_ms=cost, first_ms=first_ms, rows={})
    w = data["w"].cuda()
    for n in (4, 2, 7, 8):
        args = inputs(data, n)
        y, ms = timed(call)
        ref = args[0] @ w.T + args[1]
        if n == 4:
            verify(first, ref, data["ids"])
        result["rows"][n] = dict(ms=ms, **verify(y, ref, data["ids"]))
    store("load", result)


if __name__ == "__main__":
    {"build": build, "load": load}[sys.argv[1]]()
