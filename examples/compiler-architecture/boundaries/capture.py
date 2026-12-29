"""Separate capture, backend execution and visible effects. No Inductor or CUDA."""
import torch


def probe(host_call, whole, fail=False):
    torch.compiler.reset()
    timeline, log, graphs = [], [], []

    @torch.compiler.disable
    def observe(c):
        log.append(float(c[0, 0]))
        timeline.append(("observe", log[-1]))

    def model(x, w, b):
        c = x @ w
        if host_call:
            observe(c)
        return (c + b).relu()

    class Injected(Exception):
        pass

    def backend(gm, _):
        graphs.append(gm)
        key = len(graphs)
        timeline.append(("compile", key))

        def invoke(*args):
            timeline.append(("enter", key))
            if fail and key == 2:
                raise Injected()
            y = gm(*args)
            timeline.append(("leave", key))
            return y
        return invoke

    compiled = torch.compile(model, backend=backend, fullgraph=whole, dynamic=False)
    x = torch.tensor([[1., -2., 3.], [4., 0., -1.]])
    w = torch.tensor([[2., 0.], [1., 5.], [1., -2.]])
    b = torch.tensor([1., 2.])
    print("observe", host_call, "fullgraph", whole, "fault", fail)
    for data in (x, x+1):
        try:
            y = compiled(data, w, b)
        except torch._dynamo.exc.Unsupported:
            assert host_call and whole and not log and not timeline
            print("Unsupported before backend or observation")
            return
        except Injected:
            assert fail and log == [3.] and timeline[-1] == ("enter", 2)
            print("failed in region 2", timeline, "visible", log)
            model(data, w, b)  # deliberately bad recovery for the experiment
            assert log == [3., 3.]
            print("restart from entry", log)
            return
        assert not fail and not (host_call and whole)
        torch.testing.assert_close(y, (data @ w + b).relu(), atol=0, rtol=0)
        print("request", timeline, "visible", log)
        timeline.clear()
    assert log == ([3., 7.] if host_call else [])
    assert len(graphs) == 1 + host_call
    for i, g in enumerate(graphs, 1):
        print("region", i)
        print(g.code.strip())


if __name__ == "__main__":
    print(torch.__version__)
    for host in (False, True):
        for full in (False, True):
            probe(host, full)
    probe(True, False, fail=True)
