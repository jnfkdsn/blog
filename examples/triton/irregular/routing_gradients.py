"""CPU FP64 checks for fixed-selection routing derivatives and expert granularity.

Run from blog: python examples/triton/irregular/routing_gradients.py
The selected set is held fixed when differentiating; TopK boundary changes are
tested separately. This is a local derivative check, not a training experiment.
"""
import argparse
import json
import math
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "runs/irregular/routing_gradients.json")
    args = parser.parse_args()
    z = torch.tensor([1.4, 0.7, -0.3, -1.2], dtype=torch.float64)
    selected = torch.tensor([0, 1])
    rho = 2.5
    p, s = z.softmax(0), z.sigmoid()
    beta_soft, beta_sig = p[selected] / p[selected].sum(), s[selected] / s[selected].sum()

    def soft_selected(v):
        scores = v.softmax(0)[selected]
        return rho * scores / scores.sum()

    def sig_selected(v):
        scores = v.sigmoid()[selected]
        return rho * scores / scores.sum()

    def selected_jacobian(beta, factor):
        out = torch.zeros(2, 4, dtype=z.dtype)
        out[:, selected] = rho * (torch.diag(beta) - beta[:, None] * beta[None, :]) * factor[None, :]
        return out

    expected = {
        "raw_softmax": torch.diag(p) - p[:, None] * p[None, :],
        "raw_sigmoid": torch.diag(s * (1 - s)),
        "selected_softmax": selected_jacobian(beta_soft, torch.ones_like(beta_soft)),
        "selected_sigmoid": selected_jacobian(beta_sig, 1 - s[selected]),
    }
    funcs = {"raw_softmax": lambda v: v.softmax(0), "raw_sigmoid": lambda v: v.sigmoid(),
             "selected_softmax": soft_selected, "selected_sigmoid": sig_selected}
    checks = {}
    for name, fun in funcs.items():
        jac = torch.autograd.functional.jacobian(fun, z)
        eps = 1e-6
        eye = torch.eye(4, dtype=z.dtype)
        finite = torch.stack([(fun(z + eps * row) - fun(z - eps * row)) / (2 * eps) for row in eye], dim=1)
        torch.testing.assert_close(jac, expected[name], atol=1e-14, rtol=1e-13)
        torch.testing.assert_close(jac, finite, atol=5e-10, rtol=1e-7)
        checks[name] = {"jacobian": jac.tolist(), "analytic_max_error": (jac - expected[name]).abs().max().item(),
                        "finite_difference_max_error": (jac - finite).abs().max().item()}

    # For this illustration, f is an observed batch histogram, held constant.
    f = torch.tensor([0.6, 0.3, 0.1, 0.0], dtype=z.dtype)
    lam, experts = 0.01, 4
    aux = lambda v: lam * experts * (f * v.softmax(0)).sum()
    aux_grad = torch.autograd.functional.jacobian(aux, z)
    aux_expected = lam * experts * p * (f - (f * p).sum())
    torch.testing.assert_close(aux_grad, aux_expected, atol=1e-14, rtol=1e-13)
    batch = torch.stack([z, z * 0.5, z.flip(0)])
    batch_p = batch.softmax(-1)
    batch_grad = torch.autograd.functional.jacobian(lambda v: lam * experts * (f * v.softmax(-1).mean(0)).sum(), batch)
    batch_expected = lam * experts / len(batch) * batch_p * (f - (batch_p * f).sum(-1, keepdim=True))
    torch.testing.assert_close(batch_grad, batch_expected, atol=1e-14, rtol=1e-13)

    original = torch.tensor([0.8, 0.7, 0.6, 0.1], dtype=z.dtype)
    bias = torch.zeros(4, dtype=z.dtype, requires_grad=True)
    scores = original.clone().requires_grad_(True)
    ids = (scores + bias).topk(2).indices
    weights = scores[ids] / scores[ids].sum()
    task = (weights * torch.tensor([2.0, -1.0], dtype=z.dtype)).sum()
    bias_grad = torch.autograd.grad(task, bias, allow_unused=True)[0]
    assert bias_grad is None
    shifted_ids = (original + torch.tensor([0.0, -0.3, 0.25, 0.0])).topk(2).indices
    assert ids.tolist() == [0, 1] and shifted_ids.tolist() == [2, 0]

    changed_other = z.clone()
    changed_other[2:] += 0.5  # Still below the selected logits.
    shifted = z.clone()
    shifted[selected] += 1.0
    for fun in (soft_selected, sig_selected):
        torch.testing.assert_close(fun(changed_other), fun(z), atol=1e-14, rtol=1e-13)
    torch.testing.assert_close(soft_selected(shifted), soft_selected(z), atol=1e-14, rtol=1e-13)
    assert not torch.allclose(sig_selected(shifted), sig_selected(z))

    T, E, k, D, F, m = 32, 8, 2, 128, 256, 8
    coarse = {"params": 3 * E * D * F, "flops": 6 * T * k * D * F, "hidden_elements": T * k * F,
              "boundary_elements_each": T * k * D, "mean_rows": T * k // E, "subsets": math.comb(E, k)}
    fine = {"params": 3 * m * E * D * (F // m), "flops": 6 * T * m * k * D * (F // m),
            "hidden_elements": T * m * k * (F // m), "boundary_elements_each": T * m * k * D,
            "mean_rows": T * m * k // (m * E), "subsets": math.comb(m * E, m * k)}
    for key in ("params", "flops", "hidden_elements", "mean_rows"):
        assert coarse[key] == fine[key]
    assert fine["boundary_elements_each"] == m * coarse["boundary_elements_each"]
    report = {"kind": "CPU FP64 analytic/autograd/finite-difference checks; fixed selected set", "torch": torch.__version__,
              "logits": z.tolist(), "selected": selected.tolist(), "rho": rho, "checks": checks,
              "aux_gradient": aux_grad.tolist(), "batch_aux_max_error": (batch_grad - batch_expected).abs().max().item(),
              "bias_gradient": None, "bias_changes_selection": [ids.tolist(), shifted_ids.tolist()],
              "selected_shift": {"soft_before": soft_selected(z).tolist(), "soft_after": soft_selected(shifted).tolist(),
                                 "sigmoid_before": sig_selected(z).tolist(), "sigmoid_after": sig_selected(shifted).tolist()},
              "granularity": {"T": T, "D": D, "m": m, "coarse": coarse, "fine": fine}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"PASS: 4 Jacobians, auxiliary gradient, selection bias, shift/independence and granularity -> {args.output}")


if __name__ == "__main__":
    main()
