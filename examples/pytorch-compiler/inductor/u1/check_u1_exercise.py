"""Verify an explicit U1 exercise implementation (never falls back to reference)."""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import bench_ms, cuda_kernels  # noqa: E402

import torch  # noqa: E402
from torch._inductor import ir  # noqa: E402
from torch._inductor.virtualized import V  # noqa: E402


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("student_u1", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_stencil_fn(k: int, taps: int):
    def curve_then_stencil(x: torch.Tensor) -> torch.Tensor:
        if k == 0:
            a = x * 1.1 + 0.05
        else:
            a = x
            for _ in range(k):
                a = torch.tanh(a * 1.1 + 0.05)
        n = x.numel()
        w = n - taps + 1
        acc = a[0:w]
        for i in range(1, taps):
            acc = acc + a[i : w + i]
        return acc

    return curve_then_stencil


def _actual_lowering_and_kernels(x: torch.Tensor, k: int, taps: int, threshold: int) -> tuple[list[int], int]:
    fn = _make_stencil_fn(k, taps)
    realized_ops: list[int] = []
    orig_realize = ir.StorageBox.realize

    def spy_realize(self, *a, **kw):
        was_pw = isinstance(self.data, ir.Pointwise)
        oc = self.data.inner_fn_opcount().num_ops if was_pw else None
        out = orig_realize(self, *a, **kw)
        if was_pw and oc is not None:
            realized_ops.append(oc)
        return out

    torch._dynamo.reset()
    ir.StorageBox.realize = spy_realize
    try:
        compiled = torch.compile(
            fn,
            fullgraph=True,
            options={"realize_opcount_threshold": threshold},
        )
        got = compiled(x)
    finally:
        ir.StorageBox.realize = orig_realize

    torch.testing.assert_close(got, fn(x), rtol=1e-4, atol=1e-4)
    ks = cuda_kernels(compiled, x)
    return realized_ops, len(ks)


def check_part1(mod) -> None:
    cases = [
        # (k, taps, threshold) covering CSE constants, strict `>`, mid-loop realize_hint,
        # partial-sum splitting, and vertical fusion of stencil partial sums.
        (0, 3, 30),
        (0, 3, 5),
        (0, 3, 4),
        (0, 5, 4),
        (1, 4, 10),
        (2, 4, 30),
        (5, 5, 30),
        (5, 5, 18),
        (5, 5, 17),
        (11, 3, 30),
    ]

    # Ensure student function is an analytical model, not calling torch.compile itself.
    t0 = time.perf_counter()
    preds = {}
    for cfg in cases:
        out = mod.predict_stencil_lowering(*cfg)
        assert (
            isinstance(out, tuple)
            and len(out) == 2
            and isinstance(out[0], list)
            and all(isinstance(v, int) for v in out[0])
            and isinstance(out[1], int)
        ), f"predict_stencil_lowering{cfg} must return (list[int], int), got {out!r}"
        preds[cfg] = out
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert elapsed_ms < 50.0, (
        f"predict_stencil_lowering took {elapsed_ms:.1f} ms for 10 calls; "
        "derive counts from the lowering rules instead of invoking torch.compile"
    )

    x = torch.randn(1 << 18, device="cuda")
    for cfg in cases:
        pred_ops, pred_k = preds[cfg]
        real_ops, real_k = _actual_lowering_and_kernels(x, *cfg)
        print(
            f"[Part 1] (k={cfg[0]:2d}, taps={cfg[1]}, thr={cfg[2]:2d}) "
            f"predicted=({pred_ops}, {pred_k})  actual=({real_ops}, {real_k})"
        )
        assert (pred_ops, pred_k) == (real_ops, real_k), (
            f"Mismatch for (k={cfg[0]}, taps={cfg[1]}, threshold={cfg[2]}): "
            f"predicted ({pred_ops}, {pred_k}) vs actual Inductor ({real_ops}, {real_k})"
        )


def check_part2(mod) -> None:
    choices_cls = mod.SelectiveHorizontalChoices

    def vertical_observable(x, y, z):
        a = torch.relu(x + y)
        return a, a * z

    def high_share_horizontal(x, y):
        return torch.sin(x + y), torch.cos(x - y)

    def tiny_bias_horizontal(x1, x2, bias):
        return torch.sin(x1 + bias), torch.cos(x2 + bias)

    n = 1 << 24
    v_args = tuple(torch.randn(n, device="cuda") for _ in range(3))
    h_args = tuple(torch.randn(n, device="cuda") for _ in range(2))
    b_args = (
        torch.randn(16384, 1024, device="cuda"),
        torch.randn(16384, 1024, device="cuda"),
        torch.randn(1024, device="cuda"),
    )

    torch._dynamo.reset()
    c_bias_def = torch.compile(tiny_bias_horizontal, fullgraph=True)
    k_bias_def = cuda_kernels(c_bias_def, *b_args)
    assert len(k_bias_def) == 1, f"Unexpected baseline kernel count: {k_bias_def}"

    torch._dynamo.reset()
    with V.set_choices_handler(choices_cls()):
        c_vert = torch.compile(vertical_observable, fullgraph=True)
        c_high = torch.compile(high_share_horizontal, fullgraph=True)
        c_bias = torch.compile(tiny_bias_horizontal, fullgraph=True)

        torch.testing.assert_close(c_vert(*v_args), vertical_observable(*v_args), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(c_high(*h_args), high_share_horizontal(*h_args), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(c_bias(*b_args), tiny_bias_horizontal(*b_args), rtol=1e-4, atol=1e-4)

        k_vert = cuda_kernels(c_vert, *v_args)
        k_high = cuda_kernels(c_high, *h_args)
        k_bias = cuda_kernels(c_bias, *b_args)
        ms_bias = bench_ms(c_bias, *b_args)
    ms_bias_def = bench_ms(c_bias_def, *b_args)

    print(f"[Part 2] vertical_observable   : {len(k_vert)} kernel(s) (expected 1)")
    print(f"[Part 2] high_share_horizontal : {len(k_high)} kernel(s) (expected 1)")
    print(f"[Part 2] tiny_bias_horizontal  : default {len(k_bias_def)} -> custom {len(k_bias)} kernel(s) (expected 2)")
    print(f"[Part 2] tiny_bias timing (informational): default {ms_bias_def:.3f} ms, custom {ms_bias:.3f} ms")
    assert len(k_vert) == 1, f"Vertical fusion must remain 1 kernel, got {k_vert}"
    assert len(k_high) == 1, f"High-overlap horizontal fusion must remain 1 kernel, got {k_high}"
    assert len(k_bias) == 2, f"4 KiB shared bias horizontal fusion should stay 2 kernels, got {k_bias}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solution", type=Path)
    parser.add_argument("--part", type=int, choices=(1, 2),
                        help="Run only the lowering prediction (1) or fusion policy (2).")
    args = parser.parse_args()
    mod = load_module(args.solution)
    if args.part in (None, 1):
        check_part1(mod)
    if args.part in (None, 2):
        check_part2(mod)
    if args.part is None:
        print("All U1 lowering-prediction, fusion-choice, and numerical checks passed.")
    else:
        print(f"U1 Part {args.part} checks passed.")


if __name__ == "__main__":
    main()
