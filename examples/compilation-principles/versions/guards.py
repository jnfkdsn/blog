"""Record two different reuse decisions. Run as a fresh process on CPU."""

from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch._inductor.graph import GraphLowering

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transform"))
from fx_shift import single


def probe(dynamic):
    torch._dynamo.reset()
    sources, built, calls = [], [], []

    def backend(gm, args):
        version = len(built) + 1
        built.append(gm.code)
        fn = torch._inductor.compile(gm, args)

        def run(*actual):
            calls.append(version)
            return fn(*actual)

        return run

    print("dynamic", dynamic, flush=True)
    model = torch.compile(single, backend=backend, dynamic=dynamic, fullgraph=True)
    with patch.object(GraphLowering, "save_output_code", sources.append):
        for m, n, transposed in [
            (3, 17, False),
            (3, 17, True),
            (3, 17, False),
            (3, 19, False),
            (3, 1, False),
            (3, 17, True),
        ]:
            x = (torch.arange(m * n, dtype=torch.float32) % 13 - 6).reshape(m, n)
            if transposed:
                x = x.T.contiguous().T
            b = torch.zeros(n)
            before = len(calls)
            actual = model(x, b)
            assert len(calls) == before + 1
            assert torch.equal(actual, single(x, b))
            print(
                "shape",
                (m, n),
                "stride",
                x.stride(),
                "built",
                len(built),
                "ran",
                calls[-1],
                "sources",
                len(sources),
                flush=True,
            )
    for i, source in enumerate(sources, 1):
        print("wrapper", i)
        for line in source.splitlines():
            if (
                line.strip().startswith(("assert_size_stride(", "cpp_fused_"))
                and " = async_compile" not in line
            ):
                print(" ", line.strip())
    if not sources:
        raise RuntimeError("Check PyTorch version and disable Inductor caches")


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("torch", torch.__version__, torch.version.git_version)
    probe(False)
    probe(True)
