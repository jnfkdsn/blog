"""The FLA stages on fixed inputs. Compare every row, final states, and packed boundaries."""

import json
import sys
from itertools import accumulate

import torch
import fla
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as chunk
from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as recurrent
from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd as step
from fla.ops.utils.index import prepare_chunk_indices
from device import device, measure, pair, relative

H = 16
D = 128


def inputs(b, t):
    gen = torch.Generator().manual_seed(300)

    def rand(*s):
        return torch.randn(*s, generator=gen)

    q, k = (torch.nn.functional.normalize(rand(b, t, H, D), dim=-1) for _ in range(2))
    vals = [z.bfloat16() for z in (q, k, rand(b, t, H, D))]
    return tuple(
        p.cuda()
        for p in [
            *vals,
            -0.02 * rand(b, t, H).abs(),
            rand(b, t, H).sigmoid(),
            rand(b, H, D, D) * 0.02,
        ]
    )


def oracle(q, k, v, g, beta, h):
    # Input q and k have already been normalized and rounded.
    q, k, v, g, beta, h = [p.double() for p in (q, k, v, g, beta, h)]
    rows = []
    for i in range(q.shape[1]):
        prior = g[:, i].exp()[:, :, None, None] * h
        key = k[:, i, :, :, None]
        r = beta[:, i, :, None] * (v[:, i] - (key * prior).sum(2))
        h = prior + key * r[:, :, None, :]
        rows.append((q[:, i, :, :, None] * h).sum(2) * D**-0.5)
    return torch.stack(rows, 1), h


def packed():
    lengths = [65, 31, 129]
    edges = list(accumulate(lengths, initial=0))
    data = inputs(1, edges[-1])[:-1]
    h = inputs(3, 1)[-1]
    cu = torch.tensor(edges, dtype=torch.long, device="cuda")
    ids = prepare_chunk_indices(cu, 64)
    opts = dict(initial_state=h, output_final_state=True, cu_seqlens=cu)
    out, final, inside = chunk(*data, **opts, return_intermediate_states=True)
    expected_y, expected_h, starts = [], [], []
    for j, (lo, hi) in enumerate(zip(edges, edges[1:])):
        y, z = oracle(*(x[:, lo:hi] for x in data), h[j : j + 1])
        expected_y.append(y)
        expected_h.append(z)
        for a in range(lo, hi, 64):
            starts.append(
                h[j : j + 1] if a == lo else oracle(*(x[:, lo:a] for x in data), h[j : j + 1])[1]
            )
    truth = torch.cat(expected_y, 1), torch.cat(expected_h)
    assert inside.shape[1] == len(starts) == len(ids)
    start_error = relative(inside[0], torch.cat(starts))
    assert torch.equal(inside[0, 0], h[0].bfloat16())
    changed = h.clone()
    changed[0] += 1
    alt, alt_state = chunk(*data, **dict(opts, initial_state=changed))
    assert torch.equal(alt[:, 65:], out[:, 65:]) and torch.equal(alt_state[1:], final[1:])
    assert not torch.equal(alt[:, :65], out[:, :65])
    # A dedicated one-step experiment. Only a private state may be overwritten.
    q, k, v, g, beta = inputs(3, 1)[:-1]
    protected = final.clone()
    private = final.clone()
    y, ht = step(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=private,
        output_final_state=True,
        inplace_final_state=True,
        scale=D**-0.5,
    )
    assert private.data_ptr() == ht.data_ptr() and not torch.equal(private, protected)
    fresh = recurrent(q, k, v, g=g, beta=beta, initial_state=final, output_final_state=True)
    assert torch.equal(protected, final)
    torch.testing.assert_close((y, ht), fresh, atol=0, rtol=0)
    swapped = recurrent(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=final.transpose(-1, -2).contiguous(),
        output_final_state=True,
        state_v_first=True,
    )
    bad = recurrent(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=final.transpose(-1, -2).contiguous(),
        output_final_state=True,
    )
    return dict(
        edges=edges,
        indices=ids.tolist(),
        entry_dtype=str(inside.dtype),
        entry_errors=start_error,
        chunk=pair((out, final), truth),
        fused=pair(recurrent(*data[:3], g=data[3], beta=data[4], **opts), truth),
        other_requests_unchanged=True,
        in_place_exact=True,
        successor=pair(fresh, oracle(q, k, v, g, beta, truth[1])),
        vk=pair((swapped[0], swapped[1].transpose(-1, -2)), fresh),
        transpose_only=float((bad[0].float() - y.float()).norm() / y.float().norm()),
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    record = dict(device=device(2600), fla=fla.__version__, packed=packed())
    print(record["packed"], file=sys.stderr)
    for b, t in ((1, 1), (1, 16), (1, 64), (1, 129), (1, 512), (1, 2048), (16, 128)):
        *data, h = inputs(b, t)
        expected = oracle(*data, h)
        opts = dict(initial_state=h, output_final_state=True)
        cases = {"recurrent": lambda: recurrent(*data[:3], g=data[3], beta=data[4], **opts)}
        for m in (32, 64):
            cases["chunk" + str(m)] = lambda m=m: chunk(*data, chunk_size=m, **opts)
        checks = {name: pair(f(), expected) for name, f in cases.items()}
        times = measure(cases, repeat=8, rounds=15)
        print(b, t, {k: v["us"] for k, v in times.items()}, file=sys.stderr)
        record[f"{b}x{t}"] = dict(errors=checks, times=times)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
