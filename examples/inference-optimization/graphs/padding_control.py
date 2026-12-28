"""Paired CUDA graph replays. Control row padding in one process, then isolate GEMM."""

import os
from pathlib import Path

import torch
from torch._inductor import config
from modes import capture, measure, launches, save
from qwen import collect, Tail, Qwen3ForCausalLM, Tokenizer, first


@torch.no_grad()
def main():
    torch.manual_seed(902)
    root = Path(os.environ["Q3"])
    model = (
        Qwen3ForCausalLM.from_pretrained(
            root, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    tails, _, gold, schedule = collect(model, Tokenizer.from_file(str(root / "tokenizer.json")))
    assert [t["take"] for t in schedule["turns"]] == [[0, 3], [2, 3]]
    head = Tail(model)
    x, take = [t.clone() for t in tails[0]]

    def stage(i):
        x.copy_(tails[i][0])
        take.copy_(tails[i][1])

    fx, reference, storage = [], {}, {}
    runs = {"graph": capture(lambda: head(x, take))[0]}

    # Keep both executables alive. Reset only Dynamo between variants.
    def backend(gm, inputs):
        fx.append(gm.code)
        return torch._inductor.compile(gm, inputs)

    for rows in (2, 8):
        name = f"compiled{rows}"
        torch._dynamo.reset()
        with config.patch({"shape_padding": rows == 8, "force_shape_pad": rows == 8}):
            fn = torch.compile(head, backend=backend, dynamic=False, fullgraph=True)
            reference[name] = [fn(*pair).clone() for pair in tails]
            runs[name] = capture(lambda: fn(x, take))[0]
    assert len(fx) == 2 and fx[0] == fx[1]
    errors = []
    for i in (0, 1):
        stage(i)
        for name, run in runs.items():
            y = run()
            storage[name] = y.untyped_storage().nbytes()
            assert y.shape == (2, 151936) and torch.equal(
                y, gold[i] if name == "graph" else reference[name][i]
            )
            assert storage[name] == (8 if name == "compiled8" else 2) * 151936 * 2, storage
        errors.append(
            [
                first.distance(a, b)
                for a, b in zip(reference["compiled2"][i], reference["compiled8"][i], strict=True)
            ]
        )

    # Same base pointer and weight. Only submit a projection. The six extra
    # rows have already been zeroed and never participate in the input copy.
    inputs = [head.norm(h.index_select(0, t)) for h, t in tails]
    buf = inputs[0].new_zeros((8, inputs[0].shape[1]))

    def change(i):
        buf[:2].copy_(inputs[i])

    change(0)
    gemm = {f"mm{n}": capture(lambda: head.head(buf[:n]))[0] for n in (2, 8)}
    equal = []
    for i in (0, 1):
        change(i)
        a, b = gemm["mm2"](), gemm["mm8"]()
        assert torch.equal(a, gold[i]) and not b[2:].count_nonzero()
        equal.append(int((a != b[:2]).sum()))

    traces = {k: launches("control-" + k, f) for k, f in (runs | gemm).items()}
    for f in (runs | gemm).values():
        for _ in range(10):
            f()
    tail = measure(runs, stage, rounds=30, count=32)
    projection = measure(gemm, change, rounds=30, count=32)
    save(
        "control",
        dict(
            model=first.REV,
            storage=storage,
            traces=traces,
            compiled_diff=errors,
            projection_changed=equal,
            tail=tail,
            projection=projection,
        ),
    )


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    with config.patch({"triton.cudagraphs": False, "fx_graph_cache": False}):
        main()
