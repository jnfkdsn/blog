"""Small controlled calls to the installed compiler and dispatcher. Does not run a model."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Box

import torch
import vllm
from vllm.compilation.decorators import _verify_source_unchanged
from vllm.config import CUDAGraphMode as CG
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor as Desc
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, _is_compatible


def guards():
    counts = []

    def backend(gm, example_inputs):
        counts.append(len(list(gm.graph.nodes)))
        return gm.forward

    def f(x, sign):
        if sign:
            return x + 1
        return x - 1

    fn = torch.compile(f, backend=backend, fullgraph=True, dynamic=False)
    table = []
    for size, sign in [(4, True), (7, True), (7, False), (4, True)]:
        x = torch.arange(size)
        torch._dynamo.mark_dynamic(x, 0)
        assert torch.equal(fn(x, sign), f(x, sign))
        table.append([size, sign, len(counts)])
    assert [e[-1] for e in table] == [1, 1, 2, 2]

    def broken(x):
        y = x + 1
        torch._dynamo.graph_break()
        return y * 2

    try:
        torch.compile(broken, backend=backend, fullgraph=True)(torch.zeros(3))
    except torch._dynamo.exc.Unsupported as exc:
        return table, type(exc).__name__
    raise AssertionError("unexpectedly captured an explicit break")


def stale():
    # Use a temporary fixture only. Do not edit any real compiled source.
    name = "_book_local_source"
    with TemporaryDirectory() as d:
        path = Path(d) / "fixture.py"
        saved = "def f(x): return x + 1\n"
        module = type(sys)(name)
        module.__file__ = str(path)
        sys.modules[name] = module
        try:
            cfg = Box(compilation_config=Box(traced_files=set()))
            sources = Box(inlined_sources=[Box(module=name, content=saved)])
            path.write_text(saved)
            _verify_source_unchanged(sources, cfg)
            path.write_text(saved.replace("+ 1", "+ 2"))
            try:
                _verify_source_unchanged(sources, cfg)
            except RuntimeError as exc:
                assert "Source code has changed" in str(exc)
                return str(exc)
            raise AssertionError("a source change was missed")
        finally:
            del sys.modules[name]


def dispatch():
    # Same number of rows, different request capacity and different upper bound.
    limited = Desc(CG.FULL, 8, 4, max_query_len=3)
    mixed = Desc(CG.PIECEWISE, 8, None)
    m = object.__new__(CudaGraphManager)
    m._graphs_captured = True
    m._lora_dispatch_map = {}
    m._decode_descs = {}
    m._candidates = {(8, 0): [limited, mixed]}
    rows = []
    for n, upper, micro in [(3, 3, 1), (3, 4, 1), (3, None, 1), (5, 2, 1), (3, 3, 2)]:
        args = (n, 8, None, 0, upper, micro)
        flags = [_is_compatible(obj, *args) for obj in (limited, mixed)]
        answer = m.dispatch(*args)
        rows.append([n, upper, micro, flags, answer.cg_mode.name])
    assert [r[-1] for r in rows] == ["FULL", "PIECEWISE", "PIECEWISE", "PIECEWISE", "NONE"]
    return rows


if __name__ == "__main__":
    assert vllm.__version__ == "0.36.0"
    rows, error = guards()
    print(json.dumps(dict(guards=rows, interruption=error, invalidation=stale(), dispatch=dispatch())))
