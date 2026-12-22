"""Check a reader's decoder on their own rows. See README for the cache and label convention."""
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F


def check(model, ids, labels, future, *, kv_heads=None, restored=None, atol=1e-10, rtol=1e-9):
    """model(ids, past) -> (logits, [(K,V), ...]); no mutable global state.

    labels[b,t] is scored against output t. -100 ignores an output, never an input.
    Set eval mode first. The parameters still require gradients.
    """
    if model.training or (restored is not None and restored.training):
        raise ValueError("use eval mode for this deterministic comparison")
    if ids.ndim != 2 or ids.shape != labels.shape or ids.shape != future.shape:
        raise ValueError("expected [batch, time] for all three tensors")
    n = ids.shape[1]
    if n < 4 or not (labels[:, -1] != -100).all():
        raise ValueError("use at least four positions and score the last output")
    if not torch.equal(ids[:, :-1], future[:, :-1]) or (ids[:, -1] == future[:, -1]).any():
        raise ValueError("change only the final input, in every example")

    def close(got, want, where):
        torch.testing.assert_close(got, want, rtol=rtol, atol=atol, msg=lambda why: where + "\n" + why)

    def validate(logits, past, length):
        if logits.ndim != 3 or logits.shape[:2] != (len(ids), length) or not torch.isfinite(logits).all():
            raise ValueError("expected finite [batch, time, vocabulary] logits")
        if not past:
            raise ValueError("expected at least one cache layer")
        for key, value in past:
            for tensor in (key, value):
                if tensor.ndim != 4 or tensor.shape[0] != len(ids) or tensor.size(2) != length:
                    raise ValueError("expected [batch, kv_heads, time, width] in every layer")
                if kv_heads is not None and tensor.size(1) != kv_heads:
                    raise ValueError("check stored KV head count before expansion")

    def grads(z):
        names, params = zip(*[(k, p) for k, p in model.named_parameters() if p.requires_grad])
        loss = F.cross_entropy(z.flatten(0, 1), labels.flatten(), ignore_index=-100)
        return dict(zip(names, torch.autograd.grad(loss, params, allow_unused=True)))

    ref, states = model(ids, None)
    validate(ref, states, n)
    baseline = grads(ref)
    if not any(g is not None and g.count_nonzero() for g in baseline.values()):
        raise ValueError("use a test case with a nonzero reference gradient")
    with torch.no_grad():
        changed, _ = model(future, None)
        close(changed[:, :-1], ref[:, :-1], "earlier logits depend on the last input")
        if restored is not None:
            z, kv = restored(ids, None)
            close(z, ref, "reload logits")
            close(kv, states, "reload KV")

    # Include every two-piece split and the all-single-token path.
    for stops in [[i, n] for i in range(1,n)] + [list(range(1,n+1))]:
        start, past, chunks = 0, None, []
        for end in stops:
            out, past = model(ids[:, start:end], past)
            close(out, ref[:, start:end], f"logits, slice [{start},{end})")
            if len(past) != len(states):
                raise ValueError("the layer count changed during append")
            for layer, ((k,v),(a,b)) in enumerate(zip(past, states)):
                close(k, a[:, :, :end], f"layer {layer} K through {end-1}")
                close(v, b[:, :, :end], f"layer {layer} V through {end-1}")
            chunks.append(out)
            start = end
        actual = grads(torch.cat(chunks, dim=1))
        for name, want in baseline.items():
            close(actual[name], want, f"gradient of {name}, cuts {stops}")
    print("verified", len(ids), "sequences;", n, "partitions; active labels",
          int((labels != -100).sum()), "reload checked", restored is not None)


if __name__ == "__main__":
    from copying import ALL, SNAPSHOT, batch, load
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--prompts", nargs="+", choices=ALL, default=ALL)
    args = parser.parse_args()
    ids, y = batch(args.prompts)
    labels = torch.full_like(ids, -100)
    labels[:, 2:] = y
    future = ids.clone()
    future[:, -1] = 7 - ids[:, -1]  # swap the teacher-supplied answer
    check(load(args.snapshot), ids, labels, future, kv_heads=4)
